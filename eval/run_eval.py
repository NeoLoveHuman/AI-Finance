"""
Evaluation harness.

Runs every query in queries.json through the pipeline, records whether the
grounding check passed, and writes a results table. Run this after any
prompt change to see whether a fix in one place broke something elsewhere.

    python eval/run_eval.py
    MOCK_LLM=1 python eval/run_eval.py      # offline smoke test
"""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.pipeline import run  # noqa: E402

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"


def main():
    queries = json.loads((HERE / "queries.json").read_text())
    RESULTS_DIR.mkdir(exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"eval-{stamp}.csv"

    rows = []
    for q in queries:
        print(f"running {q['id']} ...", flush=True)
        try:
            res = run(question=q["question"], tickers=q["tickers"])
            grounded = all(v["passed"] for v in res.verification) if res.verification else None
            unsupported = [
                f for v in res.verification for f in v["unsupported_figures"]
            ]
            rows.append({
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected": q["expect"],
                "answer": (res.answer or "")[:500],
                "error": res.error or "",
                "grounding_passed": grounded,
                "unsupported_figures": unsupported,
                "manual_verdict": "",   # fill in by hand: pass / fail
                "failure_mode": "",     # fill in by hand
            })
        except Exception as e:
            rows.append({
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected": q["expect"],
                "answer": "",
                "error": f"{type(e).__name__}: {e}",
                "grounding_passed": False,
                "unsupported_figures": [],
                "manual_verdict": "",
                "failure_mode": "crash",
            })

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(1 for r in rows if r["grounding_passed"])
    print(f"\ngrounding check: {passed}/{len(rows)} passed")
    print(f"results written to {out_path}")
    print("\nNext step: open the CSV and fill in manual_verdict and failure_mode.")


if __name__ == "__main__":
    main()
