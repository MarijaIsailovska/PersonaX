"""
Token usage + cost estimation for Gemini calls.

Only successful API responses carry usage metadata; failed calls (401/429/503
fallbacks) have no usage and are never counted as spend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config.config import (
    GEMINI_MONTHLY_SPEND_CAP_USD,
    GEMINI_PREPAY_CREDIT_USD,
    GEMINI_PRICING_USD_PER_1M,
    GEMINI_THINKING_BILLED_AS_OUTPUT,
)


def extract_usage(response: Any) -> dict[str, int] | None:
    """Read token counts from a google.genai response's usage_metadata."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return None

    def _n(attr: str) -> int:
        return int(getattr(meta, attr, None) or 0)

    return {
        "prompt_tokens": _n("prompt_token_count"),
        "output_tokens": _n("candidates_token_count"),
        "thinking_tokens": _n("thoughts_token_count"),
        "total_tokens": _n("total_token_count"),
    }


def billed_output_tokens(usage: dict[str, int]) -> int:
    out = usage.get("output_tokens", 0)
    if GEMINI_THINKING_BILLED_AS_OUTPUT:
        out += usage.get("thinking_tokens", 0)
    return out


def estimate_cost_usd(usage: dict[str, int] | None, model: str) -> float | None:
    """Estimated USD cost of one call; None if no usage or the model is unpriced."""
    if not usage:
        return None
    prices = GEMINI_PRICING_USD_PER_1M.get(model)
    if prices is None:
        return None
    return (
        usage.get("prompt_tokens", 0) * prices["input"]
        + billed_output_tokens(usage) * prices["output"]
    ) / 1_000_000


@dataclass
class CostTracker:
    model: str
    n_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    _unpriced: bool = field(default=False, repr=False)

    def add(self, usage: dict[str, int] | None) -> float | None:
        """Record a successful call. Returns its cost (None if not counted)."""
        if not usage:
            return None
        self.n_calls += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        self.thinking_tokens += usage.get("thinking_tokens", 0)
        cost = estimate_cost_usd(usage, self.model)
        if cost is None:
            self._unpriced = True
        else:
            self.cost_usd += cost
        return cost

    @property
    def priced(self) -> bool:
        return not self._unpriced and self.model in GEMINI_PRICING_USD_PER_1M

    @property
    def total_cost_usd(self) -> float:
        return self.baseline_cost_usd + self.cost_usd

    @property
    def avg_cost_per_athlete(self) -> float:
        return self.cost_usd / self.n_calls if self.n_calls else 0.0

    def running_line(self) -> str:
        if not self.priced:
            return f"cost: n/a (no pricing for {self.model})"
        return (
            f"cost this run ${self.cost_usd:.4f} "
            f"(cumulative ${self.total_cost_usd:.4f}) | "
            f"${self.avg_cost_per_athlete * 100:.4f}/100 athletes"
        )

    def print_summary(self, total_athletes: int, already_done: int = 0) -> None:
        n = self.n_calls
        billed_out = self.output_tokens + (
            self.thinking_tokens if GEMINI_THINKING_BILLED_AS_OUTPUT else 0
        )
        print()
        print("Token / cost statistics (successful calls only)")
        print("-" * 56)
        print(f"  model:                      {self.model}")
        print(f"  successful (billed) calls:  {n}")
        print(f"  total prompt tokens:        {self.prompt_tokens:,}")
        print(f"  total output tokens:        {self.output_tokens:,}")
        print(f"  total thinking tokens:      {self.thinking_tokens:,}")
        print(f"  billed output tokens:       {billed_out:,}"
              + ("  (output + thinking)" if GEMINI_THINKING_BILLED_AS_OUTPUT else ""))
        if n:
            print(f"  avg prompt tokens/athlete:  {self.prompt_tokens / n:,.1f}")
            print(f"  avg output tokens/athlete:  {billed_out / n:,.1f}")
        if not self.priced:
            print(f"  cost: n/a — no pricing configured for {self.model}")
            return
        if not n:
            print("  no successful calls — nothing to extrapolate")
            return

        per_athlete = self.avg_cost_per_athlete
        print(f"  estimated cost so far:      ${self.cost_usd:.4f}")
        if self.baseline_cost_usd:
            print(f"  cumulative (incl. earlier): ${self.total_cost_usd:.4f}")
        print(f"  estimated cost/100 athletes: ${per_athlete * 100:.4f}")

        projected_total = per_athlete * total_athletes
        remaining = max(total_athletes - already_done - n, 0)
        projected_remaining = per_athlete * remaining
        print()
        print(f"Projection — Prompt A, all {total_athletes:,} athletes")
        print("-" * 56)
        print(f"  projected total cost:       ${projected_total:.2f}")
        print(f"  projected remaining cost:   ${projected_remaining:.2f}"
              f"  ({remaining:,} athletes left)")
        print(f"  prepay credit remaining:    ${GEMINI_PREPAY_CREDIT_USD:.2f}")
        print(f"  monthly spend cap:          ${GEMINI_MONTHLY_SPEND_CAP_USD:.2f}")
        enough_credit = projected_total <= GEMINI_PREPAY_CREDIT_USD
        under_cap = projected_total <= GEMINI_MONTHLY_SPEND_CAP_USD
        headroom = GEMINI_PREPAY_CREDIT_USD - projected_total
        print(f"  ${GEMINI_PREPAY_CREDIT_USD:.2f} credit enough?        "
              + ("YES" if enough_credit else "NO")
              + f"  (headroom ${headroom:+.2f})")
        print(f"  within ${GEMINI_MONTHLY_SPEND_CAP_USD:.2f} monthly cap?     "
              + ("YES" if under_cap else "NO"))
