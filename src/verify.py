"""
Grounding check.

Runs after every LLM stage. Pulls every number out of the generated text
and checks it against the numbers that were actually supplied as input.
Anything that appears in the output but not the input is flagged as
unsupported.

This is a blunt instrument — it will produce false positives on things like
years and list indices — but it catches the failure that matters: the model
quietly inventing a return figure.
"""

from __future__ import annotations

import json
from typing import Any, List

from src.metrics import extract_numbers
from src.schemas import VerificationResult

# Numbers that are almost never a hallucinated financial figure.
IGNORE = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 50, 100, 200, 252}

TOLERANCE = 0.01


def _numbers_in(obj: Any) -> List[float]:
    """Recursively collect every number inside a nested structure."""
    return extract_numbers(json.dumps(obj, default=str))


def verify(output_text: str, source_data: Any) -> VerificationResult:
    """Check that every figure in output_text traces back to source_data."""
    produced = extract_numbers(output_text)
    allowed = set(_numbers_in(source_data))

    unsupported = []
    for n in produced:
        if n in IGNORE or (1900 < abs(n) < 2100):  # skip round numbers and years
            continue
        if not any(abs(n - a) <= TOLERANCE for a in allowed):
            unsupported.append(n)

    if unsupported:
        return VerificationResult(
            passed=False,
            unsupported_figures=unsupported,
            note=(
                f"{len(unsupported)} figure(s) in the response could not be "
                "traced to the supplied metrics."
            ),
        )

    return VerificationResult(passed=True, note="All figures traced to source data.")
