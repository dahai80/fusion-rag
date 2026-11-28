"""Issue #167: order-scoped codebase context engine.

Factory runs need customer-repo context at order time: clone → index into a
dedicated per-order KB (id `order-{order_id}`, tenant-stamped), query during
scaffold/review stages, purge on delivery. This module is the lifecycle owner
— thin over the existing KB manager / GitLoader / search surface, no new
storage engine:

- index_repo: idempotent per order. Confidential orders (identity #119
  data-classification flag) are HARD-LOCAL: ingest is rejected when a cloud
  embedding fallback is configured, because a confidential repo must never
  reach a remote embedder — the visible 400 beats a silent leak.
- query: delegates to the regular hybrid search surface (order KBs are
  ordinary KBs; every retrieval improvement applies).
- purge: KB delete + orphan verification (the stores dir must be GONE from
  disk — acceptance criterion "no orphan embeddings").
- TTL: expires_at bound to the order; purge_expired reaps delivered/expired
  orders (preview-orchestrator egress rules call this).

Tree-sitter symbol extraction is deliberately NOT added here — the existing
chunker (incl. ASTChunker for Python) already produces symbol-bearing chunks;
a second extraction path would duplicate retrieval semantics.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

ORDER_ID_RE = re.compile(r"^[0-9a-zA-Z][0-9a-zA-Z_-]{0,63}$")
DEFAULT_TTL_SECONDS = 7 * 24 * 3600


class OrderContextError(Exception):
    pass


def order_kb_id(order_id: str) -> str:
    return f"order-{order_id}"


class OrderContextManager:
    def __init__(self, kb_manager: Any):
        self._kbm = kb_manager
        # order_id → {created_at, expires_at, confidential, tenant, repo_urls}
        # In-process lifecycle state; the KB itself persists, TTL metadata
        # lives in the KB description so purge_expired survives a restart.
        self._orders: dict[str, dict[str, Any]] = {}
        # repo_url → persistent clone dir (issue #167 incremental): reusing the
        # work dir turns every re-index into a fetch + changed-file diff instead
        # of a full re-clone + full re-parse.
        self._repo_dirs: dict[str, str] = {}

    # ── lifecycle ──

    async def index_repo(
        self,
        order_id: str,
        repo_url: str,
        branch: str = "main",
        tenant: str | None = None,
        confidential: bool = False,
        acl: dict | None = None,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        patterns: list[str] | None = None,
        contextualize: bool = False,
    ) -> dict[str, Any]:
        from .._validators import validate_git_url, validate_identifier

        if not ORDER_ID_RE.match(order_id):
            raise OrderContextError(f"invalid order_id: {order_id!r}")
        validate_identifier(order_id)
        validate_git_url(repo_url)

        # Confidential hard-local gate (#119 data classification): a cloud
        # fallback embedder would ship repo text off-box. Fail visibly.
        import os

        if confidential and os.environ.get("FUSION_RAG_FALLBACK_URL", "").strip():
            raise OrderContextError(
                "confidential order rejected: FUSION_RAG_FALLBACK_URL is configured "
                "and would send repo content to a remote embedder — unset it to "
                "index confidential orders (local fusion-mlx only)"
            )

        kb_id = order_kb_id(order_id)
        conf = "1" if confidential else "0"
        desc = (
            f"order context: order_id={order_id} confidential={conf} "
            f"expires_at={int(time.time()) + ttl_seconds}"
        )
        kb = self._kbm.create(
            name=kb_id,
            description=desc,
            kb_id=kb_id,
            tenant=tenant,
            chunk_profile="code",
        )
        self._orders[order_id] = {
            "created_at": time.time(),
            "expires_at": time.time() + ttl_seconds,
            "confidential": confidential,
            "tenant": tenant,
        }

        from ..connectors.git_loader import GitLoader

        work_dir = self._repo_dirs.get(repo_url)
        if work_dir is None:
            # Persistent clone dir owned by the manager (not the loader): the
            # loader would rmtree a temp dir in its finally block, which would
            # defeat the state file this incremental path relies on.
            import tempfile

            work_dir = tempfile.mkdtemp(prefix="fusion_order_git_")
            self._repo_dirs[repo_url] = work_dir
        loader = GitLoader(work_dir=work_dir, acl=acl)
        is_reindex = os.path.exists(os.path.join(work_dir, ".fusion-index-state"))
        docs = await loader.clone_and_index(repo_url, branch=branch, patterns=patterns, incremental=is_reindex)
        info = getattr(loader, "last_index_info", {}) or {}
        logger.info(
            "order %s repo load: mode=%s changed=%s deleted=%s",
            order_id,
            info.get("mode"),
            info.get("changed"),
            len(info.get("deleted") or []),
        )
        # Each parsed doc goes through the route-layer inline ingest path so it
        # runs the FULL pipeline (chunk → embed → vectors+BM25+metadata), the
        # same contract every other ingest path uses.
        from ..api.routes_docs import ingest_content

        results = []
        for d in docs:
            try:
                meta = d.get("metadata") or {}
                r = await ingest_content(
                    kb_id,
                    {
                        "content_type": d.get("doc_type", "text"),
                        "content": d.get("content", ""),
                        "doc_name": d.get("file_name", f"repo-{uuid4().hex[:8]}"),
                        "metadata": meta,
                        # GitLoader stamps repo-level ACL inside metadata; the
                        # ingest path captures per-doc ACL from the top key.
                        "acl": meta.get("acl"),
                        # Default OFF for repo ingest: contextualization is one
                        # serial LLM call PER FILE — a 600-file repo would spend
                        # ~100 min in LLM round-trips and blow the issue
                        # acceptance (<10 min index). Code chunks carry their
                        # own symbols; callers opt in per request.
                        "contextualize": contextualize,
                    },
                )
                results.append(r)
            except Exception as e:
                logger.warning("order index: doc %s failed: %s", d.get("file_name"), e)
                results.append({"error": str(e)})
        indexed = sum(1 for r in results if not r.get("error"))
        failed = len(results) - indexed
        logger.info(
            "order %s repo indexed: kb=%s files=%d ok=%d failed=%d confidential=%s",
            order_id,
            kb_id,
            len(docs),
            indexed,
            failed,
            confidential,
        )
        return {
            "order_id": order_id,
            "kb_id": kb_id,
            "storage_path": kb.storage_path,
            "files_found": len(docs),
            "files_indexed": sum(1 for r in results if not r.get("error")),
            "files_failed": sum(1 for r in results if r.get("error")),
            "chunks": sum(int(r.get("chunks", 0) or 0) for r in results),
            "confidential": confidential,
            "expires_at": self._orders[order_id]["expires_at"],
        }

    def get(self, order_id: str) -> dict[str, Any] | None:
        try:
            kb = self._kbm.get(order_kb_id(order_id))
        except KeyError:
            return None
        return {
            "order_id": order_id,
            "kb_id": kb.id,
            "storage_path": kb.storage_path,
            "docs": kb.file_count,
            "chunks": kb.chunk_count,
            "confidential": "confidential=1" in (kb.config.description or ""),
        }

    def purge(self, order_id: str) -> dict[str, Any]:
        kb_id = order_kb_id(order_id)
        try:
            kb = self._kbm.get(kb_id)
        except KeyError:
            raise OrderContextError(f"no order context for {order_id!r}") from None
        storage_path = kb.storage_path
        deleted = self._kbm.delete(kb_id)
        import os

        orphan = os.path.exists(storage_path)
        if orphan:
            logger.error("order purge: storage dir STILL EXISTS after delete: %s", storage_path)
        else:
            logger.info("order purge: %s removed, no orphan embeddings at %s", kb_id, storage_path)
        self._orders.pop(order_id, None)
        return {
            "order_id": order_id,
            "kb_id": kb_id,
            "deleted": deleted,
            "storage_path": storage_path,
            "orphan_embeddings": orphan,
        }

    def purge_expired(self, now: float | None = None) -> list[str]:
        now = now if now is not None else time.time()
        purged = []
        # kbm.list() returns to_dict() rows — description lives flat.
        for row in self._kbm.list():
            desc = row.get("description") or ""
            kb_id = row.get("id") or ""
            if not desc.startswith("order context:") or not kb_id.startswith("order-"):
                continue
            m = re.search(r"expires_at=(\d+)", desc)
            if m and int(m.group(1)) <= now:
                order_id = kb_id.removeprefix("order-")
                try:
                    self.purge(order_id)
                    purged.append(order_id)
                except OrderContextError as e:
                    logger.warning("purge_expired: %s: %s", kb_id, e)
        return purged
