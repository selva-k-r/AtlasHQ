"""Push for speed, pull as the safety net.

- ``parse_confluence_webhook`` turns a Confluence webhook (Data Center event
  names: page_created, page_updated, page_removed, page_trashed, page_restored,
  page_moved, content_permissions_updated, space_permissions_updated) into a
  ``ChangeEvent``.
- ``parse_azure_devops_push`` turns an Azure DevOps ``git.push`` service hook
  into the commit id and the changed file paths, so only those files are
  re-chunked.
- ``ChangeLedger`` keeps a content hash per source; ``diff`` says which sources
  are new, changed, unchanged or deleted, so only changed chunks are re-embedded
  and deleted sources lose their chunks.
- ``FreshnessTracker`` records the time from a source change to the index and
  flags runs that miss the target (15 minutes by default).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

CONTENT_EVENTS = {"page_created": "upsert", "page_updated": "upsert", "page_restored": "upsert",
                  "page_moved": "upsert", "blog_created": "upsert", "blog_updated": "upsert",
                  "page_removed": "delete", "page_trashed": "delete", "blog_removed": "delete",
                  "blog_trashed": "delete"}
PERMISSION_EVENTS = {"content_permissions_updated", "space_permissions_updated"}


@dataclass
class ChangeEvent:
    source_type: str
    action: str                 # upsert | delete | permissions
    item_id: str = ""
    space_key: str = ""
    title: str = ""
    changed_at: Optional[datetime] = None
    commit: str = ""
    branch: str = ""
    repository: str = ""
    paths_changed: List[str] = field(default_factory=list)
    paths_deleted: List[str] = field(default_factory=list)


def _ts(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    try:
        v = float(value)
        return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc)
    except (TypeError, ValueError):
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None


def parse_confluence_webhook(payload: Dict[str, Any]) -> Optional[ChangeEvent]:
    event = str(payload.get("event") or payload.get("webhookEvent") or "")
    item = payload.get("page") or payload.get("blog") or payload.get("content") or {}
    if event in CONTENT_EVENTS:
        action = CONTENT_EVENTS[event]
    elif event in PERMISSION_EVENTS:
        action = "permissions"
    else:
        return None
    return ChangeEvent(source_type="confluence", action=action, item_id=str(item.get("id", "")),
                       space_key=str(item.get("spaceKey") or (payload.get("space") or {}).get("key", "")),
                       title=str(item.get("title", "")),
                       changed_at=_ts(payload.get("timestamp") or item.get("modificationDate")))


def parse_azure_devops_push(payload: Dict[str, Any], default_branch: str = "refs/heads/main") -> Optional[ChangeEvent]:
    """Azure DevOps service hook ``git.push``.

    The push payload names the branch and the new commit id. When the payload's
    commits carry ``changes`` they are used directly; otherwise the sync job
    asks the Git REST API for that commit's changes before re-chunking.
    """
    if payload.get("eventType") != "git.push":
        return None
    resource = payload.get("resource") or {}
    ref_updates = resource.get("refUpdates") or []
    branch = ref_updates[0].get("name", "") if ref_updates else ""
    commit = ref_updates[0].get("newObjectId", "") if ref_updates else ""
    changed, deleted = set(), set()
    for c in resource.get("commits") or []:
        for change in c.get("changes") or []:
            path = (change.get("item") or {}).get("path", "")
            if not path:
                continue
            (deleted if change.get("changeType") == "delete" else changed).add(path.lstrip("/"))
    return ChangeEvent(source_type="azure_devops", action="upsert", commit=commit, branch=branch,
                       repository=str((resource.get("repository") or {}).get("name", "")),
                       changed_at=_ts(resource.get("date") or payload.get("createdDate")),
                       paths_changed=sorted(changed - deleted), paths_deleted=sorted(deleted))


def is_indexed_branch(event: ChangeEvent, indexed_branches: Iterable[str] = ("refs/heads/main",)) -> bool:
    """Index main by default; add develop only if people ask about work in progress."""
    return not event.branch or event.branch in set(indexed_branches)


def hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


class ChangeLedger:
    """Content hash per source, stored in SQLite, to find new, changed and deleted sources."""

    def __init__(self, path: str = "data/change_ledger.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True) if path != ":memory:" else None
        self.conn = sqlite3.connect(path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS ledger (source TEXT PRIMARY KEY, content_hash TEXT, "
                          "commit_id TEXT, indexed_at TEXT)")

    def known(self) -> Dict[str, str]:
        return dict(self.conn.execute("SELECT source, content_hash FROM ledger"))

    def diff(self, current: Dict[str, str], scope_prefix: str = "") -> Dict[str, List[str]]:
        """``current`` maps source -> content hash for one full or scoped pull."""
        known = {s: h for s, h in self.known().items() if s.startswith(scope_prefix)}
        return {
            "new": sorted(s for s in current if s not in known),
            "changed": sorted(s for s in current if s in known and known[s] != current[s]),
            "unchanged": sorted(s for s in current if known.get(s) == current[s]),
            "deleted": sorted(s for s in known if s not in current),
        }

    def record(self, source: str, content_hash: str, commit_id: str = "") -> None:
        self.conn.execute("INSERT OR REPLACE INTO ledger VALUES (?, ?, ?, ?)",
                          (source, content_hash, commit_id, datetime.now(timezone.utc).isoformat()))
        self.conn.commit()

    def forget(self, source: str) -> None:
        self.conn.execute("DELETE FROM ledger WHERE source = ?", (source,))
        self.conn.commit()


def delete_source_chunks(vector_store: Any, source: str) -> int:
    """Remove every chunk of a deleted or moved source from a Chroma-style store."""
    collection = getattr(vector_store, "_collection", None)
    if collection is None:
        return 0
    found = collection.get(where={"source": source})
    ids = found.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)


class FreshnessTracker:
    """Minutes from a source edit to the index, against a target."""

    def __init__(self, target_minutes: float = 15.0, log_path: str = "logs/freshness.jsonl"):
        self.target = target_minutes
        self.log_path = Path(log_path)

    def record(self, source: str, changed_at: Optional[datetime],
               indexed_at: Optional[datetime] = None, found: bool = True) -> Dict[str, Any]:
        indexed_at = indexed_at or datetime.now(timezone.utc)
        lag = None if (changed_at is None or not found) else (indexed_at - changed_at).total_seconds() / 60.0
        entry = {"source": source, "changed_at": changed_at.isoformat() if changed_at else None,
                 "indexed_at": indexed_at.isoformat(),
                 "lag_minutes": round(lag, 2) if lag is not None else None,
                 "within_target": lag is not None and lag <= self.target}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def summary(self) -> Dict[str, Any]:
        if not self.log_path.exists():
            return {"count": 0}
        rows = [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        lags = sorted(r["lag_minutes"] for r in rows if r.get("lag_minutes") is not None)
        if not lags:
            return {"count": len(rows)}
        p95 = lags[min(len(lags) - 1, int(round(0.95 * (len(lags) - 1))))]
        return {"count": len(rows), "median_minutes": lags[len(lags) // 2], "p95_minutes": p95,
                "share_within_target": sum(1 for r in rows if r.get("within_target")) / len(rows),
                "target_minutes": self.target}
