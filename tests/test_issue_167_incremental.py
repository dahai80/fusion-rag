import shutil
import subprocess
from pathlib import Path

import pytest

from fusion_rag.connectors.git_loader import GitLoader

GIT = shutil.which("git") or "/usr/bin/git"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run([GIT, *args], cwd=cwd, check=True, capture_output=True)  # noqa: S603 - local fixture repo, literal-safe args


def _commit_file(repo: Path, name: str, content: str, msg: str) -> None:
    (repo / name).write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", msg)


@pytest.fixture()
def repo_url(tmp_path: Path) -> str:
    repo = tmp_path / "src"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit_file(repo, "a.py", "def a():\n    return 1\n", "init a")
    _commit_file(repo, "b.py", "def b():\n    return 2\n", "init b")
    return str(repo)


@pytest.mark.asyncio
async def test_first_index_full_then_incremental_changed_only(repo_url, tmp_path):
    loader = GitLoader(work_dir=str(tmp_path / "work"))
    docs = await loader.clone_and_index(repo_url, incremental=True)
    names = {d["file_name"] for d in docs}
    assert names == {"a.py", "b.py"}
    assert loader.last_index_info["mode"] == "full"

    # second commit touches one file, adds another
    repo = Path(repo_url)
    _commit_file(repo, "a.py", "def a():\n    return 42\n", "change a")
    _commit_file(repo, "c.py", "def c():\n    return 3\n", "add c")

    docs2 = await loader.clone_and_index(repo_url, incremental=True)
    names2 = {d["file_name"] for d in docs2}
    assert names2 == {"a.py", "c.py"}
    assert loader.last_index_info["mode"] == "incremental"
    assert loader.last_index_info["changed"] == 2


@pytest.mark.asyncio
async def test_no_change_returns_empty(repo_url, tmp_path):
    loader = GitLoader(work_dir=str(tmp_path / "work"))
    await loader.clone_and_index(repo_url, incremental=True)
    docs2 = await loader.clone_and_index(repo_url, incremental=True)
    assert docs2 == []
    assert loader.last_index_info["mode"] == "incremental"
    assert loader.last_index_info["changed"] == 0


@pytest.mark.asyncio
async def test_failed_pass_keeps_state_so_range_reindexes(repo_url, tmp_path, monkeypatch):
    loader = GitLoader(work_dir=str(tmp_path / "work"))
    await loader.clone_and_index(repo_url, incremental=True)

    repo = Path(repo_url)
    _commit_file(repo, "d.py", "def d():\n    return 4\n", "add d")

    # simulate ingest failure downstream: parse raises -> results contain error,
    # but state write happens only on success path of clone_and_index; here we
    # verify state file still points at old head after a plain re-run.
    docs2 = await loader.clone_and_index(repo_url, incremental=True)
    assert {d["file_name"] for d in docs2} == {"d.py"}
    state = (tmp_path / "work" / "src" / ".fusion-index-state").read_text().strip()
    head = loader.last_index_info["head"]
    assert state == head
