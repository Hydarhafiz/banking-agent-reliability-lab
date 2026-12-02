"""Run configuration loading, validation, and runtime environment bootstrap."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_core.litellm_client import FORBIDDEN_MODEL_SLUGS
from agent_core.types import AgentFeatureConfig
from eval_harness.splits import EXECUTABLE_SPLITS, PROTECTED_SPLIT, HeldOutFirewallError

SUPPORTED_RETRIEVAL_CONFIGS = frozenset(
    {
        "bm25",
        "bm25_grep",
        "golden_retrieval",
        "qwen_embeddings",
        "qwen_embeddings_grep",
    }
)
ALLOWED_RUN_ROLES = frozenset({"candidate_eval", "diagnostic_oracle", "calibration"})
DEFAULT_ORCHESTRATOR_MAX_STEPS = 200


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
    role: str = "candidate_eval"
    agent_temperature: float | None = 0.0
    agent_llm_args: dict[str, Any] = field(default_factory=dict)
    user_llm_args: dict[str, Any] = field(default_factory=dict)
    agent_features: AgentFeatureConfig = field(default_factory=AgentFeatureConfig)
    orchestrator_max_steps: int = DEFAULT_ORCHESTRATOR_MAX_STEPS
    allow_held_out_eval: bool = False


def _validate_model_slug(slug: str, role: str) -> str:
    cleaned = slug.strip()
    if not cleaned:
        raise ValueError(f"{role} model slug must be non-empty.")
    if cleaned in FORBIDDEN_MODEL_SLUGS:
        raise ValueError(
            f"{role} model slug {cleaned!r} is forbidden; pin an explicit OpenRouter model slug."
        )
    return cleaned


def build_agent_llm_args(
    run_config: RunConfig,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build safe LiteLLM extra kwargs for the agent LLM.

    When ``agent_temperature`` is ``None`` (for models like Claude Haiku 5.5 that reject
    non-default sampling parameters), ``temperature``, ``top_p``, and ``top_k`` are stripped.
    """
    merged: dict[str, Any] = {
        str(k): v for k, v in run_config.agent_llm_args.items() if v is not None
    }
    if overrides:
        for key, value in overrides.items():
            key_str = str(key)
            if value is None:
                merged.pop(key_str, None)
            else:
                merged[key_str] = value

    if run_config.agent_temperature is None:
        for sampling_param in ("temperature", "top_p", "top_k"):
            merged.pop(sampling_param, None)
    return merged


def build_user_llm_args(
    run_config: RunConfig,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build safe LiteLLM kwargs for the user simulator.

    When ``reasoning_effort`` is supplied (e.g., for GPT-5 reasoning models),
    ``temperature``/``top_p`` are not auto-injected and ``drop_params=True`` is set
    so OpenRouter/LiteLLM safely drops unsupported sampling parameters.
    """
    merged: dict[str, Any] = {
        str(k): v for k, v in run_config.user_llm_args.items() if v is not None
    }
    if overrides:
        for key, value in overrides.items():
            key_str = str(key)
            if value is None:
                merged.pop(key_str, None)
            else:
                merged[key_str] = value

    if not merged:
        return {"temperature": run_config.temperature}

    if "reasoning_effort" in merged:
        merged.setdefault("drop_params", True)
        return merged

    merged.setdefault("temperature", run_config.temperature)
    return merged


def load_run_config(
    path: Path,
    *,
    confirm_frozen_held_out_eval: bool = False,
) -> RunConfig:
    """Load and validate a JSON evaluation run configuration."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

    domain = str(raw["domain"])
    retrieval_config = str(raw["retrieval_config"])
    if retrieval_config not in SUPPORTED_RETRIEVAL_CONFIGS:
        raise ValueError(
            f"Unsupported retrieval_config {retrieval_config!r}; "
            f"allowed: {sorted(SUPPORTED_RETRIEVAL_CONFIGS)}."
        )

    default_role = (
        "diagnostic_oracle" if retrieval_config == "golden_retrieval" else "candidate_eval"
    )
    role = str(raw.get("role") or default_role)
    if role not in ALLOWED_RUN_ROLES:
        raise ValueError(f"Unsupported role {role!r}; allowed: {sorted(ALLOWED_RUN_ROLES)}.")
    if retrieval_config == "golden_retrieval" and role != "diagnostic_oracle":
        raise ValueError(
            "Runs with retrieval_config='golden_retrieval' must set role='diagnostic_oracle'."
        )

    raw_allow_held_out = raw.get("allow_held_out_eval", False)
    if not isinstance(raw_allow_held_out, bool):
        raise ValueError("allow_held_out_eval must be a JSON boolean when provided.")

    split = str(raw["split"])
    if split == PROTECTED_SPLIT:
        if not raw_allow_held_out:
            raise HeldOutFirewallError(
                "Run config targets 'held_out' without 'allow_held_out_eval': true, "
                "which is blocked by the Dev/Held-Out firewall."
            )
        if not confirm_frozen_held_out_eval:
            raise HeldOutFirewallError(
                "Run config targets 'held_out'; pass --confirm-frozen-held-out-eval "
                "(confirm_frozen_held_out_eval=True) to unlock frozen held-out evaluation."
            )
    else:
        if raw_allow_held_out:
            raise ValueError("allow_held_out_eval=true is only permitted when split='held_out'.")
        if split not in EXECUTABLE_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; allowed: {sorted(EXECUTABLE_SPLITS)}")

    agent_llm = _validate_model_slug(str(raw["agent_llm"]), "agent_llm")
    user_llm = _validate_model_slug(str(raw["user_llm"]), "user_llm")

    num_trials = int(raw.get("num_trials", 1))
    seed = int(raw.get("seed", 42))
    max_turns = int(raw["max_turns"])
    raw_orchestrator_steps = raw.get("orchestrator_max_steps")
    orchestrator_max_steps = (
        DEFAULT_ORCHESTRATOR_MAX_STEPS
        if raw_orchestrator_steps is None
        else int(raw_orchestrator_steps)
    )
    max_errors = int(raw.get("max_errors", 10))
    temperature = float(raw.get("temperature", 0.0))
    if "agent_temperature" in raw:
        raw_agent_temp = raw["agent_temperature"]
        agent_temperature = None if raw_agent_temp is None else float(raw_agent_temp)
    else:
        agent_temperature = temperature

    raw_agent_llm_args = raw.get("agent_llm_args")
    if raw_agent_llm_args is None:
        agent_llm_args: dict[str, Any] = {}
    elif isinstance(raw_agent_llm_args, dict):
        agent_llm_args = dict(raw_agent_llm_args)
    else:
        raise ValueError("agent_llm_args must be a JSON object when provided.")

    raw_user_llm_args = raw.get("user_llm_args")
    if raw_user_llm_args is None:
        user_llm_args: dict[str, Any] = {}
    elif isinstance(raw_user_llm_args, dict):
        user_llm_args = dict(raw_user_llm_args)
    else:
        raise ValueError("user_llm_args must be a JSON object when provided.")

    if num_trials <= 0:
        raise ValueError(f"num_trials must be positive, got {num_trials}")
    if max_turns <= 0:
        raise ValueError(f"max_turns must be positive, got {max_turns}")
    if orchestrator_max_steps <= 0:
        raise ValueError(f"orchestrator_max_steps must be positive, got {orchestrator_max_steps}")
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

    raw_agent_features = raw.get("agent_features")
    if raw_agent_features is None:
        agent_features = AgentFeatureConfig()
    elif isinstance(raw_agent_features, dict):
        agent_features = AgentFeatureConfig.from_mapping(raw_agent_features)
    else:
        raise ValueError("agent_features must be a JSON object when provided.")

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
        role=role,
        agent_temperature=agent_temperature,
        agent_llm_args=agent_llm_args,
        user_llm_args=user_llm_args,
        agent_features=agent_features,
        orchestrator_max_steps=orchestrator_max_steps,
        allow_held_out_eval=raw_allow_held_out,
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
