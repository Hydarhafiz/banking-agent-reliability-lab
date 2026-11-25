"""Exact Decimal USD budget guard spanning agent and user simulator calls."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

SpendSource = Literal["agent", "user"]


class BudgetExceededError(RuntimeError):
    """Raised when cumulative run spend reaches or exceeds the configured ceiling."""


class BudgetGuard:
    """Tracks token counts and enforces max USD spend across a simulation batch."""

    def __init__(
        self,
        max_run_cost_usd: Decimal,
        project_cost_ceiling_usd: Decimal,
    ) -> None:
        if max_run_cost_usd <= Decimal("0") or project_cost_ceiling_usd <= Decimal("0"):
            raise ValueError("Budget limits must be strictly positive.")
        self.max_run_cost_usd = max_run_cost_usd
        self.project_cost_ceiling_usd = project_cost_ceiling_usd
        self.effective_ceiling_usd = min(max_run_cost_usd, project_cost_ceiling_usd)

        self.agent_cost_usd = Decimal("0")
        self.user_cost_usd = Decimal("0")
        self.agent_prompt_tokens = 0
        self.agent_completion_tokens = 0
        self.user_prompt_tokens = 0
        self.user_completion_tokens = 0
        self.budget_exceeded = False

    @property
    def total_cost_usd(self) -> Decimal:
        return self.agent_cost_usd + self.user_cost_usd

    @property
    def total_prompt_tokens(self) -> int:
        return self.agent_prompt_tokens + self.user_prompt_tokens

    @property
    def total_completion_tokens(self) -> int:
        return self.agent_completion_tokens + self.user_completion_tokens

    def check_budget(self) -> None:
        """Raise BudgetExceededError if cumulative spend has reached the ceiling."""
        if self.budget_exceeded or self.total_cost_usd >= self.effective_ceiling_usd:
            self.budget_exceeded = True
            raise BudgetExceededError(
                f"Spend limit reached: total=${self.total_cost_usd:.6f} "
                f">= ceiling=${self.effective_ceiling_usd:.6f}."
            )

    def record_usage(
        self,
        source: SpendSource,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: Decimal,
    ) -> None:
        """Record tokens and USD spend for an agent or user LLM turn."""
        if cost_usd < Decimal("0"):
            raise ValueError(f"cost_usd cannot be negative, got {cost_usd}")
        if source == "agent":
            self.agent_prompt_tokens += prompt_tokens
            self.agent_completion_tokens += completion_tokens
            self.agent_cost_usd += cost_usd
        elif source == "user":
            self.user_prompt_tokens += prompt_tokens
            self.user_completion_tokens += completion_tokens
            self.user_cost_usd += cost_usd
        else:
            raise ValueError(f"Unknown spend source: {source!r}")

        if self.total_cost_usd > self.effective_ceiling_usd:
            self.budget_exceeded = True
            raise BudgetExceededError(
                f"Spend limit exceeded after {source} turn: "
                f"total=${self.total_cost_usd:.6f} > ceiling=${self.effective_ceiling_usd:.6f}."
            )
