"""Append-only audit log: who asked what, and which chunks came back."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class AuditLogger:
    def __init__(self, path: str = "logs/audit.jsonl", store_question_text: bool = True):
        self.path = Path(path)
        self.store_question_text = store_question_text

    def record(self, user_id: str, question: str, chunk_sources: List[str],
               outcome: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry = {
            "at": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
            "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
            "chunks": chunk_sources,
            "outcome": outcome,  # answered | no_access | error
        }
        if self.store_question_text:
            entry["question"] = question
        if extra:
            entry.update(extra)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry
