"""Mask personal data at ingest so raw PII never reaches the vector store or the model.

Uses Microsoft Presidio when it is installed (``pip install presidio-analyzer
presidio-anonymizer``) and always runs built-in recognizers for formats Presidio
does not cover by default, such as the UAE Emirates ID.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

# Emirates ID: 784-YYYY-NNNNNNN-C, with or without dashes or spaces.
EMIRATES_ID = re.compile(r"\b784[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d\b")
# Card numbers: 13 to 19 digits, optionally grouped; confirmed with the Luhn check.
CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
# Phones: international (+971 55 123 4567) or local with a leading 0 (055 123 4567).
PHONE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s-]?\(?\d{1,4}\)?(?:[\s-]?\d{2,4}){2,3}|0\d{1,2}[\s-]?\d{3}[\s-]?\d{4})(?!\w)")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass
class MaskResult:
    text: str
    counts: Dict[str, int]


class PIIMasker:
    """Replace PII with typed placeholders such as ``<EMIRATES_ID>``."""

    def __init__(self, use_presidio: bool = True, mask_emails: bool = True, mask_phones: bool = True):
        self.mask_emails = mask_emails
        self.mask_phones = mask_phones
        self._analyzer = None
        self._anonymizer = None
        if use_presidio:
            try:  # optional dependency
                from presidio_analyzer import AnalyzerEngine
                from presidio_anonymizer import AnonymizerEngine

                self._analyzer = AnalyzerEngine()
                self._anonymizer = AnonymizerEngine()
            except Exception as exc:  # pragma: no cover - depends on the environment
                logger.info(f"Presidio not available, using built-in recognizers only: {exc}")

    def mask(self, text: str) -> MaskResult:
        counts: Dict[str, int] = {}
        if not text:
            return MaskResult(text, counts)

        def sub(pattern: re.Pattern, label: str, value: str, check=None) -> str:
            def repl(m: re.Match) -> str:
                if check and not check(m.group(0)):
                    return m.group(0)
                counts[label] = counts.get(label, 0) + 1
                return f"<{label}>"
            return pattern.sub(repl, value)

        out = sub(EMIRATES_ID, "EMIRATES_ID", text)
        out = sub(CARD_CANDIDATE, "CARD_NUMBER", out, check=luhn_ok)
        out = sub(IBAN, "IBAN", out)
        if self.mask_emails:
            out = sub(EMAIL, "EMAIL", out)
        if self.mask_phones:
            out = sub(PHONE, "PHONE", out, check=lambda s: 9 <= sum(c.isdigit() for c in s) <= 15)

        if self._analyzer is not None:  # pragma: no cover - optional path
            try:
                results = self._analyzer.analyze(text=out, language="en")
                if results:
                    out = self._anonymizer.anonymize(text=out, analyzer_results=results).text
                    for r in results:
                        counts[r.entity_type] = counts.get(r.entity_type, 0) + 1
            except Exception as exc:
                logger.warning(f"Presidio masking failed, built-in masking kept: {exc}")
        return MaskResult(out, counts)

    def find_unmasked(self, text: str) -> List[Tuple[str, str]]:
        """Return PII still present in text (used by the security eval)."""
        found = [("EMIRATES_ID", m.group(0)) for m in EMIRATES_ID.finditer(text)]
        found += [("CARD_NUMBER", m.group(0)) for m in CARD_CANDIDATE.finditer(text) if luhn_ok(m.group(0))]
        return found
