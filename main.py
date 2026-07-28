"""
CLI entrypoint.

    python main.py --tickers RELIANCE.NS TCS.NS --question "How have these done?"
    MOCK_LLM=1 python main.py --tickers AAPL --question "test"   # no API key needed
"""

from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

load_dotenv()

from src.pipeline import run  # noqa: E402  (must follow load_dotenv)


def parse_weights(pairs):
    if not pairs:
        return None
    out = {}
    for p in pairs:
        ticker, _, w = p.partition("=")
        out[ticker] = float(w)
    return out


def main():
    ap = argparse.ArgumentParser(description="AI Financial Advisor")
    ap.add_argument("--tickers", nargs="+", required=True,
                    help="e.g. RELIANCE.NS TCS.NS  or  AAPL MSFT")
    ap.add_argument("--question", required=True)
    ap.add_argument("--risk", default="moderate",
                    choices=["conservative", "moderate", "aggressive"])
    ap.add_argument("--period", default="1y",
                    help="1mo, 6mo, 1y, 2y, 5y")
    ap.add_argument("--weights", nargs="*", default=None,
                    help="Optional portfolio weights, e.g. AAPL=60 MSFT=40")
    ap.add_argument("--json", action="store_true",
                    help="Print the full pipeline result as JSON")
    args = ap.parse_args()

    result = run(
        question=args.question,
        tickers=args.tickers,
        risk_profile=args.risk,
        period=args.period,
        weights=parse_weights(args.weights),
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
        return

    if result.error:
        print(f"\nError: {result.error}\n")
        print(result.answer)
        return

    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result.answer)

    if result.risk:
        print("\n" + "-" * 70)
        print(f"Risk level : {result.risk.risk_level}")
        print(f"Verdict    : {result.risk.verdict}")
        print(f"Flags      : concentration={result.risk.concentration_flag}  "
              f"drawdown={result.risk.drawdown_flag}")

    print("\n" + "-" * 70)
    print("GROUNDING CHECK")
    for v in result.verification:
        status = "PASS" if v["passed"] else "FAIL"
        print(f"  [{status}] {v['stage']}: {v['note']}")
        if v["unsupported_figures"]:
            print(f"          unsupported: {v['unsupported_figures']}")
    print()


if __name__ == "__main__":
    main()
