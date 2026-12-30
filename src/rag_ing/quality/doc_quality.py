"""Parse, deduplicate, version and score documents before they are chunked.

The output feeds two places: a trust score stored on each document (used to
break ranking ties: approved, current, owned content wins) and a quality report
for content owners (duplicates, orphans with no owner, stale pages).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

APPROVAL_LABELS = {"approved", "reviewed", "verified", "official", "published"}
DRAFT_LABELS = {"draft", "wip", "deprecated", "obsolete", "archived"}
VERSION_SUFFIX = re.compile(r"[\s_\-]*(?:v|version\s*)(\d+(?:\.\d+)*)\s*$", re.IGNORECASE)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def shingles(text: str, size: int = 5) -> Set[str]:
    words = normalize(text).split()
    return {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def parse_date(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def base_title_and_version(title: str) -> Tuple[str, Optional[Tuple[int, ...]]]:
    m = VERSION_SUFFIX.search(title or "")
    if not m:
        return normalize(title), None
    return normalize(title[: m.start()]), tuple(int(p) for p in m.group(1).split("."))


@dataclass
class QualityReport:
    exact_duplicates: List[Tuple[str, str]] = field(default_factory=list)   # (kept, duplicate)
    near_duplicates: List[Tuple[str, str, float]] = field(default_factory=list)
    superseded: List[Tuple[str, str]] = field(default_factory=list)          # (current, older)
    orphans: List[str] = field(default_factory=list)
    stale: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in ("exact_duplicates", "near_duplicates", "superseded", "orphans", "stale")}


class DocumentQuality:
    def __init__(self, near_duplicate_threshold: float = 0.9, stale_after_days: int = 365,
                 now: Optional[datetime] = None):
        self.near_threshold = near_duplicate_threshold
        self.stale_after_days = stale_after_days
        self.now = now or datetime.now(timezone.utc)

    def trust_score(self, meta: Dict[str, Any]) -> float:
        """0..1: approval label, merged code, named owner, recent update."""
        labels = {str(l).lower() for l in (meta.get("labels") or [])} if not isinstance(meta.get("labels"), str) \
            else {l.strip().lower() for l in meta["labels"].split(",")}
        score = 0.4
        if labels & APPROVAL_LABELS or str(meta.get("status", "")).lower() in APPROVAL_LABELS:
            score += 0.25
        if labels & DRAFT_LABELS or meta.get("superseded"):
            score -= 0.3
        if meta.get("source_type") in {"git_repo", "azure_devops"} and meta.get("branch") in {"main", "master"}:
            score += 0.15  # merged into the production branch
        if meta.get("owner"):
            score += 0.1
        updated = parse_date(meta.get("last_modified_date") or meta.get("modified") or meta.get("date"))
        if updated:
            age = (self.now - updated).days
            score += 0.1 if age <= 90 else (0.0 if age <= self.stale_after_days else -0.1)
        return round(max(0.0, min(1.0, score)), 3)

    def process(self, docs: List[Any]) -> Tuple[List[Any], QualityReport]:
        """Return the documents to index (duplicates dropped, flags set) and a report."""
        report = QualityReport()
        seen: Dict[str, str] = {}
        kept: List[Any] = []
        for doc in docs:
            meta = doc.metadata
            src = str(meta.get("source", ""))
            h = content_hash(doc.page_content)
            meta["content_hash"] = h
            if h in seen:
                report.exact_duplicates.append((seen[h], src))
                continue
            seen[h] = src
            kept.append(doc)

        sigs = [(d, shingles(d.page_content)) for d in kept]
        dropped: Set[int] = set()
        for i in range(len(sigs)):
            if i in dropped:
                continue
            for j in range(i + 1, len(sigs)):
                if j in dropped:
                    continue
                sim = jaccard(sigs[i][1], sigs[j][1])
                if sim >= self.near_threshold:
                    a, b = sigs[i][0].metadata, sigs[j][0].metadata
                    report.near_duplicates.append((str(a.get("source")), str(b.get("source")), round(sim, 3)))
                    b["near_duplicate_of"] = str(a.get("source"))

        groups: Dict[str, List[Tuple[Tuple[int, ...], Any]]] = {}
        for doc in kept:
            base, version = base_title_and_version(str(doc.metadata.get("title", "")))
            if version is not None:
                groups.setdefault(base, []).append((version, doc))
        for versions in groups.values():
            if len(versions) < 2:
                continue
            versions.sort(key=lambda v: v[0], reverse=True)
            current = versions[0][1]
            for _, older in versions[1:]:
                older.metadata["superseded"] = True
                older.metadata["superseded_by"] = str(current.metadata.get("source"))
                report.superseded.append((str(current.metadata.get("source")), str(older.metadata.get("source"))))

        for doc in kept:
            meta = doc.metadata
            if not meta.get("owner") and meta.get("source_type") not in {"git_repo"}:
                report.orphans.append(str(meta.get("source")))
            updated = parse_date(meta.get("last_modified_date") or meta.get("modified"))
            if updated and (self.now - updated).days > self.stale_after_days:
                meta["stale"] = True
                report.stale.append(str(meta.get("source")))
            meta["trust_score"] = self.trust_score(meta)
        return kept, report


def conflict_note(chunks: Iterable[Any]) -> Optional[str]:
    """When retrieved chunks come from different versions of one document, say so with dates and owners."""
    by_base: Dict[str, List[Dict[str, Any]]] = {}
    for c in chunks:
        meta = getattr(c, "metadata", {}) or {}
        base, _ = base_title_and_version(str(meta.get("title", "")))
        if base:
            by_base.setdefault(base, []).append(meta)
    notes = []
    for base, metas in by_base.items():
        sources = {m.get("source") for m in metas}
        if len(sources) > 1 and any(m.get("superseded") for m in metas):
            parts = [f"{m.get('title')} (updated {m.get('last_modified_date') or 'unknown'}, owner {m.get('owner') or 'unknown'})"
                     for m in metas]
            notes.append("These sources disagree or overlap: " + "; ".join(parts))
    return "\n".join(notes) or None
