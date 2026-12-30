"""Answer-level evals: groundedness (Ragas faithfulness) and honest misses.

Needs a working index and the Azure OpenAI keys in .env, because it generates
real answers. Use a different model as the Ragas judge from the one answering
(set it in config.yaml under evaluation), and spot-check about a tenth of the
judged answers by hand.

    groundedness   share of claims in each answer backed by a retrieved chunk
    honest_misses  share of no-answer trick questions answered with
                   "I couldn't find ..." instead of a confident guess

Usage (after `python main.py --ingest`):
    python scripts/evaluate_answers.py --questions eval/tuva_questions.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MISS_MARKERS = ("couldn't find", "could not find", "no information", "don't have access", "not in the sources")


def is_honest_miss(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in MISS_MARKERS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default=str(ROOT / "eval" / "tuva_questions.yaml"))
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = parser.parse_args()

    from src.rag_ing.answering import SecureAnswerService
    from src.rag_ing.evaluation.ragas_integration import RAGASEvaluator
    from src.rag_ing.orchestrator import RAGOrchestrator
    from src.rag_ing.security.access import UserContext

    rag = RAGOrchestrator(args.config)
    service = SecureAnswerService(rag.query_retrieval, rag.llm_orchestration)
    judge = RAGASEvaluator(rag.settings)
    user = UserContext.anonymous()
    questions = yaml.safe_load(Path(args.questions).read_text())["questions"]

    faithfulness, misses, rows = [], [], []
    for q in questions:
        result = service.answer(q["question"], user)
        if q.get("no_answer"):
            ok = is_honest_miss(result["response"])
            misses.append(ok)
            rows.append([q["id"], "honest_miss", int(ok)])
            continue
        found = service.retrieve(q["question"], user)
        contexts = [d.page_content for d in found["documents"]]
        scores = asyncio.run(judge.evaluate_rag_response(q["question"], result["response"], contexts))
        faithfulness.append(scores.faithfulness)
        rows.append([q["id"], "faithfulness", f"{scores.faithfulness:.3f}"])

    groundedness = sum(faithfulness) / len(faithfulness) if faithfulness else 0.0
    honest = sum(misses) / len(misses) if misses else 0.0
    print(f"groundedness (Ragas faithfulness): {groundedness:.3f} over {len(faithfulness)} questions")
    print(f"honest misses: {honest:.3f} over {len(misses)} trick questions")

    log = ROOT / "logs" / "answer_eval_runs.csv"
    log.parent.mkdir(exist_ok=True)
    new = not log.exists()
    with log.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["run_at_utc", "question_id", "metric", "value"])
        at = datetime.now(timezone.utc).isoformat()
        for r in rows:
            w.writerow([at, *r])
    return 0


if __name__ == "__main__":
    sys.exit(main())
