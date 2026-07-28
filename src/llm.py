"""
LLM client wrapper.

Thin layer over any OpenAI-compatible endpoint. Two things it adds:
JSON-schema-constrained responses, and a MOCK mode so the pipeline can be
run and tested without an API key or network access.
"""

from __future__ import annotations

import json
import os
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

MOCK = os.getenv("MOCK_LLM", "").lower() in {"1", "true", "yes"}


def _client():
    from openai import OpenAI

    kwargs = {"api_key": os.getenv("OPENAI_API_KEY")}
    base = os.getenv("BASE_URL")
    if base:
        kwargs["base_url"] = base
    return OpenAI(**kwargs)


def complete(system: str, user: str) -> str:
    """Plain text completion."""
    if MOCK:
        return "[MOCK] Text response generated without calling the API."

    resp = _client().chat.completions.create(
        model=os.getenv("MODEL", "gpt-4o-mini"),
        temperature=float(os.getenv("TEMPERATURE", "0.1")),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""


def complete_structured(system: str, user: str, schema: Type[T]) -> T:
    """
    Completion constrained to a Pydantic schema.

    Falls back to JSON mode plus manual validation if the provider does not
    support native structured outputs.
    """
    if MOCK:
        return _mock_instance(schema)

    client = _client()
    model = os.getenv("MODEL", "gpt-4o-mini")
    temp = float(os.getenv("TEMPERATURE", "0.1"))

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    try:
        resp = client.beta.chat.completions.parse(
            model=model,
            temperature=temp,
            messages=messages,
            response_format=schema,
        )
        parsed = resp.choices[0].message.parsed
        if parsed is not None:
            return parsed
    except Exception:
        pass  # provider may not support parse(); fall through to JSON mode

    messages[0]["content"] += (
        "\n\nReturn ONLY valid JSON matching this schema:\n"
        + json.dumps(schema.model_json_schema(), indent=2)
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=temp,
        messages=messages,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or "{}"
    return schema.model_validate_json(raw)


def _mock_instance(schema: Type[T]) -> T:
    """Build a schema-valid dummy object so offline runs exercise the full path."""
    from src.schemas import (
        AnalysisOutput,
        RiskOutput,
        StrategyOutput,
        VerificationResult,
    )

    if schema is AnalysisOutput:
        return AnalysisOutput(
            summary="[MOCK] Prices rose over the window with moderate volatility.",
            observations=["[MOCK] observation one", "[MOCK] observation two"],
            trend="uptrend",
            figures_cited=[],
        )
    if schema is StrategyOutput:
        return StrategyOutput(
            rationale="[MOCK] Equal weight for illustration.",
            suggested_allocation={"MOCK": 100.0},
            time_horizon="medium",
            assumptions=["[MOCK] assumes historical patterns persist"],
        )
    if schema is RiskOutput:
        return RiskOutput(
            risk_level="moderate",
            concerns=["[MOCK] concentration in a single sector"],
            concentration_flag=False,
            drawdown_flag=False,
            verdict="approve_with_caution",
        )
    if schema is VerificationResult:
        return VerificationResult(passed=True, note="[MOCK]")

    raise ValueError(f"No mock defined for {schema}")
