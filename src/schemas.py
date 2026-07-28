"""
Output schemas.

Each pipeline stage is required to return JSON matching one of these
models. Free-form prose was the single biggest source of downstream
breakage — the model would return bullets one call and a table the next,
and parsing fell apart. Constraining the shape fixed it.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


class AnalysisOutput(BaseModel):
    """Stage 1 — interpret the computed metrics. No new numbers allowed."""

    summary: str = Field(description="Two or three sentences on what the data shows.")
    observations: List[str] = Field(description="Specific points drawn from the metrics.")
    trend: Literal["uptrend", "downtrend", "sideways", "unclear"]
    figures_cited: List[float] = Field(
        default_factory=list,
        description="Every number used in this response. Must all come from the input.",
    )


class StrategyOutput(BaseModel):
    """Stage 2 — propose an allocation given the analysis and the risk profile."""

    rationale: str
    suggested_allocation: dict[str, float] = Field(
        description="Ticker to percentage weight. Must sum to 100."
    )
    time_horizon: Literal["short", "medium", "long"]
    assumptions: List[str]


class RiskOutput(BaseModel):
    """Stage 3 — flag what could go wrong. Deliberately adversarial in tone."""

    risk_level: Literal["low", "moderate", "high"]
    concerns: List[str]
    concentration_flag: bool = Field(
        description="True if any single holding exceeds the configured limit."
    )
    drawdown_flag: bool = Field(
        description="True if historical max drawdown breaches the configured limit."
    )
    verdict: Literal["approve", "approve_with_caution", "reject"]


class VerificationResult(BaseModel):
    """Output of the grounding check that runs after every stage."""

    passed: bool
    unsupported_figures: List[float] = Field(default_factory=list)
    note: str = ""
