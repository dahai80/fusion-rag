"""Issue #167: order-scoped codebase context surface (/kb/orders/*).

Factory-run facade over the existing KB + ingest + search surfaces:
index a customer repo at order time, query it during scaffold/review,
purge on delivery (with orphan verification). The order engine owns the
lifecycle; this module only maps HTTP onto it."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from .auth import verify_api_key

logger = logging.getLogger(__name__)

# NOTE: require_kb_action needs a {kb_id} path param; order routes address the
# KB by order_id. Auth is enforced via verify_api_key; the delegated search
# inside /query re-runs require_kb_action("search") on the resolved order KB.
router = APIRouter(tags=["orders"], dependencies=[Depends(verify_api_key)])


def _order_engine():
    from ..engine.order_context import OrderContextManager
    from .routes import _get_kb_manager

    mgr = _get_kb_manager()
    if not hasattr(mgr, "_order_ctx"):
        mgr._order_ctx = OrderContextManager(mgr)
    return mgr._order_ctx


@router.post("/orders/{order_id}/repo")
async def index_order_repo(order_id: str, data: dict[str, Any]) -> dict[str, Any]:
    from ..engine.order_context import OrderContextError

    repo_url = str(data.get("repo_url", "")).strip()
    if not repo_url:
        raise HTTPException(400, "repo_url is required")
    try:
        return await _order_engine().index_repo(
            order_id,
            repo_url,
            branch=str(data.get("branch", "main")),
            tenant=data.get("tenant") or None,
            confidential=bool(data.get("confidential", False)),
            acl=data.get("acl") or None,
            ttl_seconds=int(data.get("ttl_seconds", 7 * 24 * 3600)),
            patterns=data.get("patterns") or None,
            contextualize=bool(data.get("contextualize", False)),
        )
    except OrderContextError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error("order repo index failed for %s: %s", order_id, e)
        raise HTTPException(502, f"repo indexing failed: {e}")


@router.post("/orders/{order_id}/query")
async def query_order_context(order_id: str, data: dict[str, Any]) -> list[dict[str, Any]]:
    # Delegate to the regular search surface — order KBs are ordinary KBs, so
    # hybrid/rerank/status filtering all apply unchanged.
    from ..engine.order_context import order_kb_id
    from .routes import _get_base
    from .routes_search import search

    kb_id = order_kb_id(order_id)
    _get_base(kb_id)
    return await search(kb_id, data, subject=None)


@router.get("/orders/{order_id}")
async def get_order_context(order_id: str) -> dict[str, Any]:
    ctx = _order_engine().get(order_id)
    if ctx is None:
        raise HTTPException(404, f"no order context for {order_id!r}")
    return ctx


@router.delete("/orders/{order_id}")
async def purge_order_context(order_id: str) -> dict[str, Any]:
    from ..engine.order_context import OrderContextError

    try:
        return _order_engine().purge(order_id)
    except OrderContextError as e:
        raise HTTPException(404, str(e))


@router.post("/orders/purge-expired")
async def purge_expired_orders() -> dict[str, Any]:
    purged = _order_engine().purge_expired()
    return {"purged": purged, "count": len(purged)}
