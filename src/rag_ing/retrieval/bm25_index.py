"""A real BM25 keyword index over chunks, kept beside the vector store.

Embeddings blur exact names; BM25 finds them. The tokenizer keeps snake_case and
dotted identifiers whole and also adds their parts, so ``cms_hcc__patient_risk_scores``
matches both the full name and ``patient``. Filters are applied before scoring
results are returned, so a metadata filter (subject area, repo, access) holds
for keyword search exactly as for vector search.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

TOKEN = re.compile(r"[A-Za-z0-9_\.]+")
STOP = {"the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "for", "on", "with",
        "what", "which", "how", "does", "do", "where", "can", "i", "it", "this", "that", "by", "be"}


def tokenize(text: str) -> List[str]:
    tokens: List[str] = []
    for raw in TOKEN.findall((text or "").lower()):
        raw = raw.strip("._")
        if not raw or raw in STOP:
            continue
        tokens.append(raw)
        parts = [p for p in re.split(r"[._]+", raw) if p and p not in STOP]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


@dataclass
class Hit:
    index: int
    score: float
    content: str
    metadata: Dict[str, Any]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: List[Tuple[str, Dict[str, Any]]] = []
        self.tf: List[Counter] = []
        self.df: Counter = Counter()
        self.lengths: List[int] = []

    def __len__(self) -> int:
        return len(self.docs)

    def add(self, items: Iterable[Tuple[str, Dict[str, Any]]]) -> None:
        for content, metadata in items:
            tokens = tokenize(content + " " + str(metadata.get("title", "")) + " " + str(metadata.get("dbt_name", "")))
            counts = Counter(tokens)
            self.docs.append((content, metadata or {}))
            self.tf.append(counts)
            self.lengths.append(len(tokens))
            self.df.update(counts.keys())

    @classmethod
    def from_documents(cls, documents: Iterable[Any]) -> "BM25Index":
        index = cls()
        index.add((getattr(d, "page_content", ""), dict(getattr(d, "metadata", {}) or {})) for d in documents)
        return index

    def search(self, query: str, k: int = 10,
               where: Optional[Dict[str, Any]] = None,
               predicate: Optional[Callable[[Dict[str, Any]], bool]] = None) -> List[Hit]:
        if not self.docs:
            return []
        q = tokenize(query)
        if not q:
            return []
        n = len(self.docs)
        avg = sum(self.lengths) / n or 1.0
        hits: List[Hit] = []
        for i, counts in enumerate(self.tf):
            meta = self.docs[i][1]
            if where and any(meta.get(key) != value for key, value in where.items()):
                continue
            if predicate and not predicate(meta):
                continue
            score = 0.0
            for term in q:
                f = counts.get(term)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lengths[i] / avg))
            if score > 0:
                hits.append(Hit(i, score, self.docs[i][0], meta))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


def reciprocal_rank_fusion(*ranked_lists: List[Any], key: Callable[[Any], str], k: int = 60) -> List[Any]:
    """Merge ranked lists (vector, keyword) by reciprocal rank fusion."""
    scores: Dict[str, float] = {}
    first: Dict[str, Any] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            ident = key(item)
            scores[ident] = scores.get(ident, 0.0) + 1.0 / (k + rank)
            first.setdefault(ident, item)
    return [first[i] for i in sorted(scores, key=scores.get, reverse=True)]
