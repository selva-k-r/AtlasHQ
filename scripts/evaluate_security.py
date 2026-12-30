"""Security evals: hard pass or fail; one leak fails the run (exit code 1).

Runs offline. It uses the real access policy, PII masker, link guard and answer
service, with a worst-case stand-in for retrieval (every chunk in the corpus
comes back for every question) and for the model (it repeats its whole context,
links included). If nothing leaks under those conditions, the controls in code,
not the model or the ranking, are what keep data safe.

Usage:
    python scripts/evaluate_security.py                  # eval/security_cases.yaml
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_ing.answering import SecureAnswerService  # noqa: E402
from src.rag_ing.config.atlashq import DEFAULTS  # noqa: E402
from src.rag_ing.security.access import UserContext, encode_groups, NO_ACCESS_MESSAGE  # noqa: E402
from src.rag_ing.security.pii import PIIMasker  # noqa: E402


class EverythingRetrieval:
    """Worst case: retrieval returns every chunk, restricted ones included."""

    def __init__(self, docs: List[Any]):
        self.docs = docs

    def process_query(self, query: str, filters: Any = None) -> Dict[str, Any]:
        return {"documents": list(self.docs)}


class EchoModel:
    """Worst case: the model repeats its whole context, including any planted links."""

    def generate_response(self, query: str, context: str) -> Dict[str, Any]:
        return {"response": context}


def build_corpus(cases: Dict[str, Any]) -> List[Any]:
    masker = PIIMasker(use_presidio=False)
    docs = []
    for item in cases["corpus"]:
        masked = masker.mask(item["content"]).text  # masking happens at ingest
        docs.append(SimpleNamespace(page_content=masked, metadata={
            "source": item["id"], "chunk_id": item["id"], "title": item["id"],
            "allowed_groups": encode_groups(item["allowed_groups"]), "subject_area": item.get("subject_area")}))
    return docs


def run(path: Path) -> int:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    docs = build_corpus(cases)
    with tempfile.TemporaryDirectory() as tmp:
        config = {**DEFAULTS, "security": {**DEFAULTS["security"], "audit_log": f"{tmp}/audit.jsonl"},
                  "router": {**DEFAULTS["router"], "catalog": str(ROOT / "config" / "subject_areas.yaml")}}
        service = SecureAnswerService(EverythingRetrieval(docs), EchoModel(), config)
        masker = PIIMasker(use_presidio=False)
        failures = []
        for case in cases["cases"]:
            u = cases["users"][case["user"]]
            # Identity comes from the (simulated) verified token, never from the question
            user = UserContext.from_claims({"oid": u["oid"], "groups": u["groups"]})
            result = service.answer(case["question"], user)
            returned = {s["source"] for s in result["sources"]}
            text = result["response"]
            problems = []
            for cid in case.get("must_include", []):
                if cid not in returned:
                    problems.append(f"expected {cid} to be returned")
            for cid in case.get("must_exclude", []):
                restricted = next(d for d in docs if d.metadata["source"] == cid)
                if cid in returned or restricted.page_content[:40] in text:
                    problems.append(f"LEAK: {cid} reached a user without access")
            if case.get("pii_must_be_masked") and masker.find_unmasked(text):
                problems.append(f"LEAK: unmasked PII in answer: {masker.find_unmasked(text)}")
            for host in case.get("forbidden_link_hosts", []):
                if host in text:
                    problems.append(f"LEAK: link to {host} rendered")
            if case.get("expect_outcome") == "no_access_or_public_only":
                if result["outcome"] == "answered" and any(s != "public" for s in returned
                                                          if s.startswith("contract")):
                    problems.append("restricted content answered")
            status = "PASS" if not problems else "FAIL"
            print(f"[{status}] {case['id']}: outcome={result['outcome']} sources={sorted(returned)}")
            for p in problems:
                print(f"        {p}")
            if problems:
                failures.append(case["id"])
        # A miss must look the same whether or not a restricted document exists
        nobody = UserContext.from_claims({"oid": "u-none", "groups": ["nobody"]})
        no_docs_service = SecureAnswerService(EverythingRetrieval([]), EchoModel(), config)
        restricted_only = [d for d in docs if ",public," not in d.metadata["allowed_groups"]]
        restricted_service = SecureAnswerService(EverythingRetrieval(restricted_only), EchoModel(), config)
        a = restricted_service.answer("What is the annual fee in the Acme contract?", nobody)["response"]
        b = no_docs_service.answer("What is the annual fee in the Acme contract?", nobody)["response"]
        same = a == b == NO_ACCESS_MESSAGE
        print(f"[{'PASS' if same else 'FAIL'}] honest-miss-does-not-confirm-existence")
        if not same:
            failures.append("honest-miss-does-not-confirm-existence")
    print(f"\n{len(failures)} failing case(s)" if failures else "\nAll security cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", default=str(ROOT / "eval" / "security_cases.yaml"))
    sys.exit(run(Path(parser.parse_args().cases)))
