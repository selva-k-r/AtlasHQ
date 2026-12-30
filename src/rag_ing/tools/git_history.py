"""Answer "what changed?" questions from git, not from embedded old versions.

Search finds the file; this tool pulls that file's log and diff on demand, and
the model explains the diff. Commit messages are also turned into chunks so
"why did this change?" can be found by search.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

SEP = "\x1f"
REC = "\x1e"


@dataclass
class Commit:
    sha: str
    author: str
    date: str
    subject: str
    body: str


class GitHistory:
    def __init__(self, repo_dir: str):
        self.repo_dir = Path(repo_dir)

    def _git(self, *args: str, timeout: int = 60) -> str:
        result = subprocess.run(["git", "-C", str(self.repo_dir), *args], capture_output=True,
                                text=True, timeout=timeout, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
        return result.stdout

    def log(self, path: Optional[str] = None, limit: int = 10, since: Optional[str] = None) -> List[Commit]:
        args = ["log", f"-n{limit}", f"--format=%H{SEP}%an{SEP}%aI{SEP}%s{SEP}%b{REC}"]
        if since:
            args.append(f"--since={since}")
        if path:
            args += ["--", path]
        commits = []
        for rec in self._git(*args).split(REC):
            parts = rec.strip("\n").split(SEP)
            if len(parts) >= 5 and parts[0]:
                commits.append(Commit(*parts[:4], parts[4].strip()))
        return commits

    def diff(self, sha: str, path: Optional[str] = None, max_chars: int = 20000) -> str:
        args = ["show", "--format=%H %s", "--stat", "--patch", sha]
        if path:
            args += ["--", path]
        out = self._git(*args)
        return out if len(out) <= max_chars else out[:max_chars] + "\n... diff truncated ..."

    def what_changed(self, path: str, limit: int = 5) -> Dict[str, Any]:
        """Recent commits that touched ``path`` with the newest diff, ready for the model to explain."""
        commits = self.log(path=path, limit=limit)
        return {"path": path,
                "commits": [c.__dict__ for c in commits],
                "latest_diff": self.diff(commits[0].sha, path) if commits else ""}

    def commit_message_chunks(self, limit: int = 500, repository: str = "", branch: str = "main") -> List[Dict[str, Any]]:
        """Commit messages as their own chunks, so the reason for a change is searchable."""
        chunks = []
        for c in self.log(limit=limit):
            files = self._git("show", "--name-only", "--format=", c.sha).split()
            chunks.append({
                "content": f"Commit {c.sha[:10]} by {c.author} on {c.date}\n{c.subject}\n\n{c.body}\n\nFiles: "
                           + ", ".join(files[:50]),
                "metadata": {"source": f"{repository}@commit/{c.sha}", "source_type": "git_commit",
                             "repository": repository, "branch": branch, "commit": c.sha,
                             "title": c.subject, "last_modified_date": c.date,
                             "files_changed": ",".join(files[:200]), "chunk_id": c.sha[:16]},
            })
        return chunks
