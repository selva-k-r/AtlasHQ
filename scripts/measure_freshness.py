"""Time how long a source change takes to show in answers (target: 15 minutes).

Edit a source page or file so it contains a unique marker (for example
``freshness-check-20261230-1``), note the time, then run:

    python scripts/measure_freshness.py --marker freshness-check-20261230-1 \\
        --changed-at 2026-12-30T10:00:00+04:00 --source "Confluence: Team page"

It searches the index every 30 seconds until a chunk containing the marker comes
back (or the timeout passes) and logs the lag to logs/freshness.jsonl.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--marker", required=True)
    p.add_argument("--changed-at", required=True, help="ISO time the source was edited")
    p.add_argument("--source", default="manual check")
    p.add_argument("--timeout-minutes", type=float, default=60)
    p.add_argument("--interval-seconds", type=float, default=30)
    p.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = p.parse_args()

    from src.rag_ing.config.atlashq import load_atlashq_config
    from src.rag_ing.ingestion.change_tracking import FreshnessTracker
    from src.rag_ing.orchestrator import RAGOrchestrator

    cfg = load_atlashq_config(args.config)["freshness"]
    tracker = FreshnessTracker(cfg["target_minutes"], cfg["log"])
    changed_at = datetime.fromisoformat(args.changed_at)
    rag = RAGOrchestrator(args.config)
    deadline = time.time() + args.timeout_minutes * 60
    while time.time() < deadline:
        rag.query_retrieval.reset_bm25_index()
        docs = rag.query_retrieval.process_query(args.marker).get("documents", [])
        if any(args.marker in d.page_content for d in docs):
            entry = tracker.record(args.source, changed_at, datetime.now(timezone.utc))
            print(f"Found after {entry['lag_minutes']} minutes (target {cfg['target_minutes']}): "
                  f"{'within' if entry['within_target'] else 'MISSED'} target")
            return 0 if entry["within_target"] else 1
        time.sleep(args.interval_seconds)
    tracker.record(args.source, changed_at, found=False)
    print("Marker not found before the timeout")
    return 1


if __name__ == "__main__":
    sys.exit(main())
