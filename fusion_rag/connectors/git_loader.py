from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from typing import Any

import pathspec

from .._validators import validate_git_url

logger = logging.getLogger(__name__)


class GitLoader:
    def __init__(self, work_dir: str = "", acl: dict | None = None):
        self.work_dir = work_dir or tempfile.mkdtemp(prefix="fusion_git_")
        self._owns_work_dir = not bool(work_dir)
        # Issue #133 (R11): repo-level ACL captured at crawl time and stamped
        # on every indexed document (validated by the caller before ingest).
        self.acl = acl

    def clone(self, repo_url: str, branch: str = "main", depth: int = 1) -> str:
        # F3 fix: validate scheme + reject ext:: (RCE via git transport/hook).
        validate_git_url(repo_url, field="repo_url")
        target = os.path.join(self.work_dir, repo_url.split("/")[-1].replace(".git", ""))
        if os.path.exists(target):
            logger.info("Git repo already cloned at %s, pulling latest", target)
            self._run_git(["git", "pull", "--ff-only"], cwd=target)
            return target
        # F3: disable hooks to block post-checkout RCE; set core.hooksPath=/dev/null.
        # --no-install-hooks is belt-and-suspenders on top of the hooksPath
        # override; older git builds reject the flag, so fall back to the
        # hooksPath-only form (the config guard is the actual protection).
        cmd = [
            "git",
            "clone",
            "-c",
            "core.hooksPath=/dev/null",
            "--no-install-hooks",
            "--branch",
            branch,
            "--depth",
            str(depth),
            repo_url,
            target,
        ]
        try:
            self._run_git(cmd)
        except RuntimeError as e:
            if "no-install-hooks" not in str(e):
                raise
            logger.warning("git build lacks --no-install-hooks; retrying with hooksPath guard only")
            cmd.pop(cmd.index("--no-install-hooks"))
            self._run_git(cmd)
        logger.info("Cloned %s (branch=%s) to %s", repo_url, branch, target)
        return target

    def list_files(
        self, repo_path: str, patterns: list[str] | None = None, ignore_file: str = ".gitignore"
    ) -> list[str]:
        gitignore_path = os.path.join(repo_path, ignore_file)
        ignore_spec = self._parse_gitignore(gitignore_path)
        all_files = []
        for root, dirs, files in os.walk(repo_path):
            if ".git" in dirs:
                dirs.remove(".git")
            rel_root = os.path.relpath(root, repo_path)
            if self._is_ignored(rel_root, ignore_spec):
                dirs.clear()
                continue
            for f in files:
                rel_path = os.path.join(rel_root, f) if rel_root != "." else f
                if self._is_ignored(rel_path, ignore_spec):
                    continue
                if patterns and not any(rel_path.endswith(p.lstrip("*")) for p in patterns):
                    continue
                all_files.append(os.path.join(root, f))
        return all_files

    async def clone_and_index(
        self,
        repo_url: str,
        branch: str = "main",
        patterns: list[str] | None = None,
        depth: int = 1,
        incremental: bool = False,
    ) -> list[dict[str, Any]]:
        # F4 fix: async + await parser.parse (was sync call to async -> coroutine,
        # AttributeError swallowed by broad except -> always returned []). M6: cleanup work_dir.
        # Issue #167 (incremental): when incremental=True and a prior index state
        # exists for this work_dir, only files changed since the last indexed
        # commit are returned (added/modified). Deleted files cannot be
        # un-ingested here (KB-level dedupe is out of scope) — they are reported
        # in last_index_info["deleted"] for the caller to handle.
        from ..engine.document import DocumentParser

        owns = self._owns_work_dir
        parser = DocumentParser()
        self.last_index_info = {}
        try:
            repo_path = self.clone(repo_url, branch=branch, depth=depth)
            head = self._run_git(["git", "rev-parse", "HEAD"], cwd=repo_path)
            state_path = os.path.join(repo_path, ".fusion-index-state")
            prev_head: str | None = None
            if incremental and os.path.exists(state_path):
                with open(state_path, encoding="utf-8") as f:
                    prev_head = f.read().strip() or None
            changed_rel: set[str] | None = None
            deleted_rel: list[str] = []
            if prev_head and prev_head != head:
                out = self._run_git(["git", "diff", "--name-only", f"{prev_head}..{head}"], cwd=repo_path)
                changed_rel = {ln.strip() for ln in out.splitlines() if ln.strip()}
            elif prev_head == head:
                changed_rel = set()
            files = self.list_files(repo_path, patterns=patterns)
            if changed_rel is not None:
                present = {os.path.relpath(f, repo_path).replace(os.sep, "/") for f in files}
                deleted_rel = sorted(p for p in changed_rel if p not in present) if prev_head != head else []
                files = [f for f in files if os.path.relpath(f, repo_path).replace(os.sep, "/") in changed_rel]
                logger.info(
                    "incremental index %s: %d changed file(s) since %s, %d deleted",
                    repo_url,
                    len(files),
                    prev_head[:12],
                    len(deleted_rel),
                )
            results = []
            for fpath in files:
                try:
                    parsed = await parser.parse(fpath)
                    results.append(
                        {
                            "file_path": fpath,
                            "file_name": os.path.basename(fpath),
                            "content": parsed.content,
                            "doc_type": parsed.doc_type.value
                            if hasattr(parsed.doc_type, "value")
                            else str(parsed.doc_type),
                            "chars": parsed.chars,
                            "metadata": {"acl": self.acl} if self.acl else {},
                        }
                    )
                except Exception as e:
                    logger.warning("Failed to parse %s: %s", fpath, e)
            logger.info("Indexed %d/%d files from %s", len(results), len(files), repo_url)
            # Persist index state only after a successful pass so a failed run
            # re-indexes the same range next time.
            with open(state_path, "w", encoding="utf-8") as f:
                f.write(head)
            self.last_index_info = {
                "mode": "incremental" if changed_rel is not None else "full",
                "head": head,
                "base": prev_head,
                "changed": len(files),
                "deleted": deleted_rel,
            }
            return results
        finally:
            if owns:
                shutil.rmtree(self.work_dir, ignore_errors=True)
                logger.debug("clone_and_index cleaned work_dir=%s", self.work_dir)

    def _run_git(self, cmd: list[str], cwd: str | None = None) -> str:
        try:
            result = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=cwd,
            )
            if result.returncode != 0:
                logger.error("git command failed: %s — %s", " ".join(cmd), result.stderr.strip())
                raise RuntimeError(f"git failed: {result.stderr.strip()}")
            return result.stdout.strip()
        except FileNotFoundError:
            raise RuntimeError("git is not installed or not in PATH")

    def _parse_gitignore(self, path: str) -> pathspec.GitIgnoreSpec:
        # M6: the old naive matcher used substring/basename compares and
        # ignored gitignore semantics — `!important.log` negation was dropped
        # (an un-ignored file stayed ignored), `**/glob` and anchored paths
        # were unsupported. Use pathspec.GitIgnoreSpec for full gitignore
        # semantics including negation.
        if not os.path.exists(path):
            return pathspec.GitIgnoreSpec.from_lines([])
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip() and not ln.strip().startswith("#")]
        return pathspec.GitIgnoreSpec.from_lines(lines)

    def _is_ignored(self, rel_path: str, ignore_spec: pathspec.GitIgnoreSpec) -> bool:
        # M6: normalize to forward slashes (pathspec matches git-style paths);
        # rel_root == "." for the repo root must not be treated as ignored.
        if not ignore_spec.patterns:
            return False
        norm = rel_path.replace(os.sep, "/")
        if norm in (".", ""):
            return False
        return ignore_spec.match_file(norm)
