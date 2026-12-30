"""Route a question to a subject area (and a tool) before searching.

The subject-area catalog lives in ``config/subject_areas.yaml``: each area has a
description, keywords and the path or docs-section patterns that tag chunks
with it at ingest. At query time the router scores the question against each
area's keywords; a confident match becomes a metadata filter, so search only
looks inside that area. When the filtered search finds too little, the caller
widens to all areas (``RouteDecision.widen``).

Status questions about a project ("what's the status of Pop Health?") go to the
Jira tool instead of vector search, because they are counts.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bm25_index import tokenize

STATUS_PATTERNS = [
    r"\bstatus of\b", r"\bhow far along\b", r"\bprogress (on|of)\b", r"\bsprint\b",
    r"\bburn[- ]?down\b", r"\bwhat'?s left\b", r"\bblockers?\b", r"\bpercent (done|complete)\b",
]
HISTORY_PATTERNS = [r"\bwhat changed\b", r"\bwho changed\b", r"\bwhen was .* changed\b", r"\bhistory of\b",
                    r"\blast commit\b", r"\bdiff\b", r"\bwhy did .* change\b"]


@dataclass
class SubjectArea:
    name: str
    description: str = ""
    keywords: List[str] = field(default_factory=list)
    path_patterns: List[str] = field(default_factory=list)
    docs_sections: List[str] = field(default_factory=list)


@dataclass
class RouteDecision:
    tool: str  # search | jira_status | git_history
    subject_area: Optional[str] = None
    confidence: float = 0.0
    filters: Dict[str, Any] = field(default_factory=dict)
    widen: bool = False


class SubjectRouter:
    def __init__(self, areas: List[SubjectArea], min_confidence: float = 0.5):
        self.areas = areas
        self.min_confidence = min_confidence

    @classmethod
    def from_yaml(cls, path: str = "config/subject_areas.yaml") -> "SubjectRouter":
        import yaml
        p = Path(path)
        if not p.exists():
            return cls([])
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        areas = [SubjectArea(name=a["name"], description=a.get("description", ""),
                             keywords=[k.lower() for k in a.get("keywords", [])],
                             path_patterns=a.get("path_patterns", []),
                             docs_sections=a.get("docs_sections", []))
                 for a in data.get("subject_areas", [])]
        return cls(areas, float(data.get("min_confidence", 0.5)))

    # ---------------- ingest side ---------------- #
    def tag(self, metadata: Dict[str, Any]) -> Optional[str]:
        """Subject area for a chunk, from its file path, dbt name or docs section."""
        path = str(metadata.get("file_path") or metadata.get("path") or "").lower().lstrip("/")
        section = str(metadata.get("section") or "").lower()
        dbt_name = str(metadata.get("dbt_name") or "").lower()
        for area in self.areas:
            if any(fnmatch.fnmatch(path, pat.lower()) for pat in area.path_patterns):
                return area.name
            if section and section in [s.lower() for s in area.docs_sections]:
                return area.name
            if dbt_name and any(dbt_name.startswith(k.replace(" ", "_")) for k in area.keywords):
                return area.name
        return None

    # ---------------- query side ---------------- #
    def route(self, question: str) -> RouteDecision:
        q = question.lower()
        if any(re.search(p, q) for p in HISTORY_PATTERNS):
            decision = RouteDecision(tool="git_history")
        elif any(re.search(p, q) for p in STATUS_PATTERNS):
            decision = RouteDecision(tool="jira_status")
        else:
            decision = RouteDecision(tool="search")
        tokens = set(tokenize(question))
        best, best_score = None, 0.0
        for area in self.areas:
            hits = 0
            for kw in area.keywords:
                kw_tokens = set(tokenize(kw))
                if kw in q or (kw_tokens and kw_tokens <= tokens):
                    hits += 1
            score = hits / (hits + 1)  # one keyword hit 0.5, two 0.67, three 0.75
            if score > best_score:
                best, best_score = area, score
        if best and best_score >= self.min_confidence:
            decision.subject_area = best.name
            decision.confidence = min(1.0, best_score)
            decision.filters = {"subject_area": best.name}
        return decision
