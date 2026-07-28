"""
Pipeline orchestration.

    data -> metrics -> analysis -> strategy -> risk -> explanation

The stages either side of the LLM calls are deterministic Python. The LLM
sits in the middle doing interpretation only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src import prompts
from src.data import DataError, fetch_snapshot
from src.llm import complete, complete_structured
from src.metrics import compute_all
from src.schemas import AnalysisOutput, RiskOutput, StrategyOutput
from src.verify import verify

# Risk limits are policy, not model output. Set here, checked in code.
MAX_SINGLE_WEIGHT_PCT = 40.0
MAX_ACCEPTABLE_DRAWDOWN_PCT = -30.0


@dataclass
class PipelineResult:
    question: str
    metrics: Dict = field(default_factory=dict)
    analysis: Optional[AnalysisOutput] = None
    strategy: Optional[StrategyOutput] = None
    risk: Optional[RiskOutput] = None
    answer: str = ""
    verification: List[Dict] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "metrics": self.metrics,
            "analysis": self.analysis.model_dump() if self.analysis else None,
            "strategy": self.strategy.model_dump() if self.strategy else None,
            "risk": self.risk.model_dump() if self.risk else None,
            "answer": self.answer,
            "verification": self.verification,
            "error": self.error,
        }


def _check_limits(metrics: Dict, weights: Dict[str, float]) -> Dict[str, bool]:
    """Compute the risk flags in code so the model cannot soften them."""
    concentration_flag = any(w > MAX_SINGLE_WEIGHT_PCT for w in weights.values())

    drawdowns = [
        v["max_drawdown_pct"] for v in metrics.get("per_ticker", {}).values()
    ]
    drawdown_flag = any(d < MAX_ACCEPTABLE_DRAWDOWN_PCT for d in drawdowns)

    return {
        "concentration_flag": concentration_flag,
        "drawdown_flag": drawdown_flag,
        "max_single_weight_limit_pct": MAX_SINGLE_WEIGHT_PCT,
        "max_acceptable_drawdown_pct": MAX_ACCEPTABLE_DRAWDOWN_PCT,
    }


def run(
    question: str,
    tickers: List[str],
    risk_profile: str = "moderate",
    period: str = "1y",
    weights: Optional[Dict[str, float]] = None,
) -> PipelineResult:
    result = PipelineResult(question=question)

    # --- Stage 0: data ---------------------------------------------------
    try:
        snapshot = fetch_snapshot(tickers, period=period)
    except DataError as e:
        result.error = str(e)
        result.answer = (
            f"I could not retrieve market data for {tickers}. "
            "Check the ticker symbols and try again."
        )
        return result

    # --- Stage 1: metrics (deterministic) --------------------------------
    metrics = compute_all(snapshot, weights=weights)
    result.metrics = metrics
    metrics_block = json.dumps(metrics, indent=2)

    # --- Stage 2: analysis -----------------------------------------------
    result.analysis = complete_structured(
        prompts.ANALYSIS_SYSTEM,
        f"USER QUESTION\n{question}\n\nMETRICS\n{metrics_block}",
        AnalysisOutput,
    )
    result.verification.append(
        {"stage": "analysis", **verify(result.analysis.summary, metrics).model_dump()}
    )

    # --- Stage 3: strategy -----------------------------------------------
    result.strategy = complete_structured(
        prompts.STRATEGY_SYSTEM,
        f"RISK PROFILE: {risk_profile}\n\n"
        f"ANALYSIS\n{result.analysis.model_dump_json(indent=2)}\n\n"
        f"METRICS\n{metrics_block}",
        StrategyOutput,
    )

    # --- Stage 4: risk flags in code, then LLM commentary ----------------
    flags = _check_limits(metrics, result.strategy.suggested_allocation)
    result.risk = complete_structured(
        prompts.RISK_SYSTEM,
        f"PROPOSED STRATEGY\n{result.strategy.model_dump_json(indent=2)}\n\n"
        f"COMPUTED RISK FLAGS\n{json.dumps(flags, indent=2)}\n\n"
        f"METRICS\n{metrics_block}",
        RiskOutput,
    )
    # Code wins over the model on the flags themselves.
    result.risk.concentration_flag = flags["concentration_flag"]
    result.risk.drawdown_flag = flags["drawdown_flag"]

    # --- Stage 5: final explanation --------------------------------------
    result.answer = complete(
        prompts.EXPLAIN_SYSTEM,
        f"QUESTION\n{question}\n\n"
        f"ANALYSIS\n{result.analysis.model_dump_json()}\n\n"
        f"STRATEGY\n{result.strategy.model_dump_json()}\n\n"
        f"RISK\n{result.risk.model_dump_json()}\n\n"
        f"METRICS\n{metrics_block}",
    )
    result.verification.append(
        {"stage": "final", **verify(result.answer, metrics).model_dump()}
    )

    return result
