"""Issue #167 acceptance benchmark: order-context indexing + retrieval.

Generates a synthetic repo (default 50k LoC), indexes it through the order
context engine (local fusion-mlx embeddings), and reports:
- index time per LoC bucket (acceptance: 50k LoC < 10 min on Apple Silicon)
- query p95 (acceptance: < 500 ms)
- retrieval hit rate on planted needle queries (feeds bench#70 report)

Run against a live fusion-rag (default http://127.0.0.1:11436). Results are
written to docs/benchmarks/order-context-bench.json. The synthetic repo and
order context are PURGED after the run — no process data left behind.

Usage:
    python scripts/order_context_bench.py [--loc 50000] [--base-url http://127.0.0.1:11436]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import string
import time
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("order-context-bench")

MODULES = ["auth", "billing", "inventory", "search", "notify", "report", "worker", "gateway"]
NEEDLES = [
    ("retry_budget_milliseconds", "RETRY_BUDGET_MS = 450  # retry budget for upstream calls"),
    ("webhook_signature_secret", "WEBHOOK_SIGNING_SECRET = 'whsec_rotated_monthly'"),
    (
        "invoice_proration_rule",
        "def compute_proration(days_active, term_days): return round(days_active / term_days, 4)",
    ),
    ("cache_eviction_policy", "CACHE_EVICTION = 'lru-with-ttl-30min'"),
    ("rate_limit_per_tenant", "TENANT_RATE_LIMIT = 1200  # requests per minute per tenant"),
]


def gen_repo(loc: int, rng: random.Random) -> dict[str, str]:
    """Synthetic Python-ish repo: files of boilerplate functions with planted needles.

    per_file counts LINES (3 lines per fn + header), so --loc is the real
    generated LoC — earlier version counted functions and overshot 2.9x.
    """
    files: dict[str, str] = {}
    per_file = 80
    n_files = max(1, loc // per_file)
    n_fns = max(1, (per_file - 5) // 3)
    for i in range(n_files):
        mod = MODULES[i % len(MODULES)]
        lines = [f"# synthetic module {mod} part {i}", f"MODULE_ID = {i}", ""]
        for f in range(n_fns):
            name = "".join(rng.choices(string.ascii_lowercase, k=10))
            lines.append(f"def fn_{name}(x, y):")
            lines.append(f"    return x * {rng.randint(1, 99)} + y - {rng.randint(0, 999)}")
            lines.append("")
        # Plant each needle exactly once, spread across files.
        if i < len(NEEDLES):
            const, impl = NEEDLES[i]
            lines.append(const.upper() + " = '" + impl + "'")
        files[f"{mod}_{i:04d}.py"] = "\n".join(lines)
    return files


def req(base: str, method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(  # noqa: S310 - operator-supplied http(s) local base url
        base + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(r, timeout=600) as resp:  # noqa: S310 - operator-supplied base url
        return json.loads(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loc", type=int, default=50000)
    ap.add_argument("--base-url", default="http://127.0.0.1:11436")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    files = gen_repo(args.loc, rng)
    total_loc = sum(f.count("\n") for f in files.values())
    order_id = f"bench-{int(time.time())}"
    logger.info("synthetic repo: %d files, %d LoC, order=%s", len(files), total_loc, order_id)

    t0 = time.perf_counter()
    # Create the KB with the engine's deterministic order kb_id so the
    # DELETE /kb/orders/{order_id} purge path (orphan verification) runs.
    kb_id = f"order-{order_id}"
    req(args.base_url, "POST", "/kb/bases", {"name": kb_id, "kb_id": kb_id, "chunk_profile": "code"})
    chunks = 0
    for name, content in files.items():
        r = req(
            args.base_url,
            "POST",
            f"/kb/bases/{kb_id}/documents/ingest",
            # contextualize=False matches the order-engine default: one serial
            # LLM call per file would dominate index time (~28s/file) and mask
            # the embed+write throughput the acceptance measures.
            {"content_type": "text", "content": content, "doc_name": name, "contextualize": False},
        )
        chunks += int(r.get("chunks", 0) or 0)
    index_s = time.perf_counter() - t0
    logger.info("indexed %d chunks in %.1fs (%.0f LoC/min)", chunks, index_s, total_loc / max(index_s / 60, 1e-9))

    latencies, hits = [], 0
    # One untimed warmup query: model/conn warmup would otherwise pollute the
    # 5-sample p95 with a cold-start outlier.
    req(args.base_url, "POST", f"/kb/bases/{kb_id}/search", {"query": "warmup", "top_k": 1})
    for const, impl in NEEDLES:
        # Realistic code lookup: query the planted SYMBOL (uppercase const);
        # hybrid=True (BM25 + vector RRF) — the order query surface passes
        # caller params through, and symbol search is what the engine serves.
        t = time.perf_counter()
        rows = req(
            args.base_url,
            "POST",
            f"/kb/bases/{kb_id}/search",
            {"query": const.upper(), "top_k": 5, "hybrid": True},
        )
        latencies.append((time.perf_counter() - t) * 1000)
        # The impl string is planted verbatim in the needle file — a hit means
        # that file's chunk made the top-5.
        if rows and any(impl in (r.get("text") or "") for r in rows[:5]):
            hits += 1
    p95 = statistics.quantiles(latencies, n=20)[-1] if len(latencies) >= 2 else latencies[0]
    logger.info("query p95=%.0fms hit_rate=%.2f (%d/%d)", p95, hits / len(NEEDLES), hits, len(NEEDLES))

    purge = req(args.base_url, "DELETE", f"/kb/orders/{order_id}")
    logger.info("purge: orphan_embeddings=%s", purge.get("orphan_embeddings"))

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "synthetic_loc": total_loc,
        "files": len(files),
        "chunks": chunks,
        "index_seconds": round(index_s, 1),
        "loc_per_minute": round(total_loc / max(index_s / 60, 1e-9)),
        "query_p95_ms": round(p95, 1),
        "hit_rate": round(hits / len(NEEDLES), 2),
        "acceptance": {
            "index_under_10min": index_s < 600,
            "query_p95_under_500ms": p95 < 500,
            "purge_clean": not purge.get("orphan_embeddings", True),
        },
    }
    out = "docs/benchmarks/order-context-bench.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("report written: %s", out)


if __name__ == "__main__":
    main()
