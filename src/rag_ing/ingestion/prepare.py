"""Steps run on every document before chunking and on every chunk before storage.

Before chunking: quality checks (duplicates, versions, trust score, stale flag)
and PII masking, so raw personal data never reaches the vector store.

After chunking: subject-area tag, stable chunk id, allowed groups (fail closed),
branch and commit tags, and a parent link for code chunks.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..quality.doc_quality import DocumentQuality
from ..retrieval.subject_router import SubjectRouter
from ..security.access import encode_groups
from ..security.pii import PIIMasker
from ..utils.structured_chunkers import chunk_id

logger = logging.getLogger(__name__)


class IngestPreparer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        sec = config["security"]
        self.masker = PIIMasker(use_presidio=sec.get("use_presidio", True)) if sec.get("mask_pii", True) else None
        q = config["quality"]
        self.quality = DocumentQuality(q.get("near_duplicate_threshold", 0.9), q.get("stale_after_days", 365)) \
            if q.get("enabled", True) else None
        self.router = SubjectRouter.from_yaml(config["router"]["catalog"]) if config["router"].get("enabled") else None
        self.default_groups = sec.get("default_groups") or []
        self.last_report: Optional[Dict[str, Any]] = None
        self.pii_counts: Dict[str, int] = {}

    def prepare_documents(self, documents: List[Any]) -> List[Any]:
        if self.quality:
            documents, report = self.quality.process(documents)
            self.last_report = report.as_dict()
            logger.info(f"Quality: {len(report.exact_duplicates)} exact duplicates dropped, "
                        f"{len(report.near_duplicates)} near duplicates, {len(report.superseded)} superseded, "
                        f"{len(report.stale)} stale, {len(report.orphans)} without an owner")
        if self.masker:
            for doc in documents:
                result = self.masker.mask(doc.page_content)
                if result.counts:
                    doc.page_content = result.text
                    doc.metadata["pii_masked"] = ",".join(sorted(result.counts))
                    for k, v in result.counts.items():
                        self.pii_counts[k] = self.pii_counts.get(k, 0) + v
            if self.pii_counts:
                logger.info(f"PII masked at ingest: {self.pii_counts}")
        return documents

    def finalize_chunks(self, chunks: List[Any]) -> List[Any]:
        for i, chunk in enumerate(chunks):
            meta = chunk.metadata
            if self.router and not meta.get("subject_area"):
                area = self.router.tag(meta)
                if area:
                    meta["subject_area"] = area
            if not meta.get("allowed_groups"):
                # Sources map their own ACLs onto allowed_groups in their connector.
                # Anything left untagged gets the configured default, or nothing (hidden).
                if self.default_groups:
                    meta["allowed_groups"] = encode_groups(self.default_groups)
            elif not isinstance(meta["allowed_groups"], str):
                meta["allowed_groups"] = encode_groups(meta["allowed_groups"])
            if not meta.get("chunk_id"):
                meta["chunk_id"] = chunk_id(str(meta.get("source", "")), meta.get("chunk_index", i),
                                            meta.get("start_line", ""), len(chunk.page_content))
            if meta.get("source_type") in {"git_repo", "azure_devops", "azure_devops_file"}:
                meta.setdefault("branch", meta.get("branch") or "main")
                meta.setdefault("commit", meta.get("commit") or "")
        return chunks
