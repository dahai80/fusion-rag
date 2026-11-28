"""Issue #167: order-scoped codebase context engine tests.

Order KB lifecycle: repo ingest (mocked GitLoader) → query via the regular
search surface → purge with orphan verification → TTL reaping. Confidential
hard-local gate: cloud fallback configured → visible rejection."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from fusion_rag.api.server import create_app
from fusion_rag.embed.client import EmbeddingClient
from fusion_rag.engine.order_context import order_kb_id


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_RAG_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FUSION_RAG_FALLBACK_URL", raising=False)
    with patch.object(
        EmbeddingClient,
        "embed_batch",
        new_callable=AsyncMock,
        side_effect=lambda texts: [[0.01] * 1024 for _ in texts],
    ), patch.object(
        EmbeddingClient, "embed", new_callable=AsyncMock, return_value=[0.01] * 1024
    ), TestClient(create_app()) as tc:
        yield tc


FAKE_DOCS = [
    {
        "file_path": "clone/auth_service.py",
        "file_name": "auth_service.py",
        "content": "def issue_token(user): return 'tok-' + user\n" * 20,
        "doc_type": "text",
        "metadata": {"acl": {"visibility": "tenant", "tenant": "acme"}},
    },
    {
        "file_path": "clone/README.md",
        "file_name": "README.md",
        "content": "# Customer repo readme\n" + "deployment notes line\n" * 30,
        "doc_type": "text",
        "metadata": {},
    },
]


def _mock_gitloader():
    return patch(
        "fusion_rag.connectors.git_loader.GitLoader.clone_and_index",
        new_callable=AsyncMock,
        return_value=FAKE_DOCS,
    )


class TestIndexRepo:
    def test_index_creates_order_kb_and_ingests(self, client):
        with _mock_gitloader():
            r = client.post(
                "/kb/orders/o-100/repo",
                json={"repo_url": "https://github.com/acme/repo.git", "tenant": "acme"},
            )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["kb_id"] == order_kb_id("o-100")
        assert body["files_indexed"] == 2
        assert body["files_failed"] == 0
        assert body["chunks"] > 0
        assert body["confidential"] is False
        # Storage-path audit surface for the confidential-tenant check.
        assert body["storage_path"].endswith(body["kb_id"])

    def test_index_idempotent_same_order(self, client):
        with _mock_gitloader():
            r1 = client.post("/kb/orders/o-100/repo", json={"repo_url": "https://github.com/acme/repo.git"})
            r2 = client.post("/kb/orders/o-200/repo", json={"repo_url": "https://github.com/acme/repo.git"})
        assert r1.json()["kb_id"] == r2.json()["kb_id"].replace("o-200", "o-100")

    def test_invalid_order_id_400(self, client):
        r = client.post("/kb/orders/bad id!/repo", json={"repo_url": "https://github.com/a/b.git"})
        assert r.status_code == 400

    def test_confidential_rejected_when_fallback_configured(self, client, monkeypatch):
        monkeypatch.setenv("FUSION_RAG_FALLBACK_URL", "https://cloud.example.com/v1")
        r = client.post(
            "/kb/orders/o-secret/repo",
            json={"repo_url": "https://github.com/acme/secret.git", "confidential": True},
        )
        assert r.status_code == 400
        assert "confidential" in r.json()["detail"]

    def test_confidential_allowed_local_only(self, client):
        with _mock_gitloader():
            r = client.post(
                "/kb/orders/o-secret/repo",
                json={"repo_url": "https://github.com/acme/secret.git", "confidential": True},
            )
        assert r.status_code == 200, r.text
        assert r.json()["confidential"] is True

    def test_missing_repo_url_400(self, client):
        assert client.post("/kb/orders/o-1/repo", json={}).status_code == 400


class TestQuery:
    def test_query_returns_search_results(self, client):
        with _mock_gitloader():
            client.post("/kb/orders/o-100/repo", json={"repo_url": "https://github.com/acme/repo.git"})
        r = client.post("/kb/orders/o-100/query", json={"query": "issue_token", "top_k": 3})
        assert r.status_code == 200, r.text
        rows = r.json()
        assert isinstance(rows, list) and rows
        assert rows[0]["chunk_id"]

    def test_query_unknown_order_404(self, client):
        r = client.post("/kb/orders/nope/query", json={"query": "x"})
        assert r.status_code == 404


class TestLifecycle:
    def test_get_context(self, client):
        with _mock_gitloader():
            client.post("/kb/orders/o-100/repo", json={"repo_url": "https://github.com/acme/repo.git"})
        r = client.get("/kb/orders/o-100")
        assert r.status_code == 200
        assert r.json()["docs"] == 2

    def test_purge_no_orphan_embeddings(self, client):
        with _mock_gitloader():
            client.post("/kb/orders/o-100/repo", json={"repo_url": "https://github.com/acme/repo.git"})
        r = client.delete("/kb/orders/o-100")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["deleted"] is True
        # Acceptance: purge verified — no orphan embeddings left on disk.
        assert body["orphan_embeddings"] is False
        import os

        assert not os.path.exists(body["storage_path"])

    def test_purge_unknown_404(self, client):
        assert client.delete("/kb/orders/ghost").status_code == 404

    def test_purge_expired_reaps_old_orders(self, client):
        import time

        with _mock_gitloader():
            client.post(
                "/kb/orders/o-old/repo",
                json={"repo_url": "https://github.com/acme/repo.git", "ttl_seconds": 1},
            )
        time.sleep(1.1)
        r = client.post("/kb/orders/purge-expired", json={})
        assert r.status_code == 200, r.text
        assert "o-old" in r.json()["purged"]
        assert client.get("/kb/orders/o-old").status_code == 404

    def test_purge_expired_spares_live_orders(self, client):
        with _mock_gitloader():
            client.post("/kb/orders/o-live/repo", json={"repo_url": "https://github.com/acme/repo.git"})
        r = client.post("/kb/orders/purge-expired", json={})
        assert "o-live" not in r.json()["purged"]
        assert client.get("/kb/orders/o-live").status_code == 200
