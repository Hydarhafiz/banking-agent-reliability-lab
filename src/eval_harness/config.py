"""Run configuration loading, validation, and runtime environment bootstrap."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_core.litellm_client import FORBIDDEN_MODEL_SLUGS
from eval_harness.splits import EXECUTABLE_SPLITS, PROTECTED_SPLIT, HeldOutFirewallError


@dataclass(frozen=True)
class ModelPricing:
    """Fallback per-1M token USD pricing stored as exact Decimals."""

    prompt_usd: Decimal
    completion_usd: Decimal


@dataclass(frozen=True)
class BudgetConfig:
    """Spend guardrails for a single run and overall project ceiling."""

    max_run_cost_usd: Decimal
    project_cost_ceiling_usd: Decimal


@dataclass(frozen=True)
class RunConfig:
    """Validated evaluation run configuration."""

    domain: str
    retrieval_config: str
    split: str
    splits_file: Path
    num_trials: int
    seed: int
    agent_llm: str
    user_llm: str
    max_turns: int
    max_errors: int
    temperature: float
    budget: BudgetConfig
    fallback_pricing_per_1m_tokens: dict[str, ModelPricing]


def _validate_model_slug(slug: str, role: str) -> str:
    cleaned = slug.strip()
    if not cleaned:
        raise ValueError(f"{role} model slug must be non-empty.")
    if cleaned in FORBIDDEN_MODEL_SLUGS:
        raise ValueError(
            f"{role} model slug {cleaned!r} is forbidden; pin an explicit OpenRouter model slug."
        )
    return cleaned


def load_run_config(path: Path) -> RunConfig:
    """Load and validate a JSON evaluation run configuration."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    domain = str(raw["domain"])
    retrieval_config = str(raw["retrieval_config"])
    if retrieval_config != "bm25":
        raise ValueError(f"M0 only permits retrieval_config='bm25', got {retrieval_config!r}.")

    split = str(raw["split"])
    if split == PROTECTED_SPLIT:
        raise HeldOutFirewallError(
            "Run config targets 'held_out', which is blocked by the Dev/Held-Out firewall."
        )
    if split not in EXECUTABLE_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; allowed: {sorted(EXECUTABLE_SPLITS)}")

    agent_llm = _validate_model_slug(str(raw["agent_llm"]), "agent_llm")
    user_llm = _validate_model_slug(str(raw["user_llm"]), "user_llm")

    num_trials = int(raw.get("num_trials", 1))
    seed = int(raw.get("seed", 42))
    max_turns = int(raw["max_turns"])
    max_errors = int(raw.get("max_errors", 10))
    temperature = float(raw.get("temperature", 0.0))

    if num_trials <= 0:
        raise ValueError(f"num_trials must be positive, got {num_trials}")
    if max_turns <= 0:
        raise ValueError(f"max_turns must be positive, got {max_turns}")
    if max_errors <= 0:
        raise ValueError(f"max_errors must be positive, got {max_errors}")

    budget_raw = raw["budget"]
    max_run_cost = Decimal(str(budget_raw["max_run_cost_usd"]))
    project_ceiling = Decimal(str(budget_raw["project_cost_ceiling_usd"]))
    if max_run_cost <= Decimal("0") or project_ceiling <= Decimal("0"):
        raise ValueError("Budget limits must be strictly positive USD amounts.")
    if max_run_cost > project_ceiling:
        raise ValueError(
            f"max_run_cost_usd ({max_run_cost}) cannot exceed "
            f"project_cost_ceiling_usd ({project_ceiling})."
        )

    pricing_raw = raw.get("fallback_pricing_per_1m_tokens") or {}
    pricing: dict[str, ModelPricing] = {}
    for slug, rates in pricing_raw.items():
        pricing[str(slug)] = ModelPricing(
            prompt_usd=Decimal(str(rates["prompt_usd"])),
            completion_usd=Decimal(str(rates["completion_usd"])),
        )

    return RunConfig(
        domain=domain,
        retrieval_config=retrieval_config,
        split=split,
        splits_file=Path(str(raw["splits_file"])),
        num_trials=num_trials,
        seed=seed,
        agent_llm=agent_llm,
        user_llm=user_llm,
        max_turns=max_turns,
        max_errors=max_errors,
        temperature=temperature,
        budget=BudgetConfig(
            max_run_cost_usd=max_run_cost,
            project_cost_ceiling_usd=project_ceiling,
        ),
        fallback_pricing_per_1m_tokens=pricing,
    )


def bootstrap_runtime_env(repo_root: Path) -> None:
    """Load .env safely and configure TAU2_DATA_DIR before importing tau2 modules."""
    dotenv_path = repo_root / ".env"
    if dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    if not os.environ.get("TAU2_DATA_DIR"):
        vendor_data = repo_root / "vendor" / "tau2-bench" / "data"
        if vendor_data.is_dir():
            os.environ["TAU2_DATA_DIR"] = str(vendor_data)
