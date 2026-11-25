"""Offline tests for RunConfig, BudgetGuard, and OpenRouter model catalog parsing."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from eval_harness.budget import BudgetExceededError, BudgetGuard
from eval_harness.config import load_run_config
from eval_harness.openrouter import check_openrouter_models
from eval_harness.splits import HeldOutFirewallError


def test_committed_m0_smoke_config_loads_and_validates() -> None:
    cfg = load_run_config(Path("configs/m0_smoke.json"))
    assert cfg.domain == "banking_knowledge"
    assert cfg.retrieval_config == "bm25"
    assert cfg.split == "smoke"
    assert cfg.num_trials == 1
    assert cfg.agent_llm == "openrouter/qwen/qwen3.7-flash"
    assert cfg.user_llm == "openrouter/google/gemini-2.5-flash"
    assert cfg.budget.max_run_cost_usd == Decimal("2.00")
    assert cfg.budget.project_cost_ceiling_usd == Decimal("20.00")


def test_run_config_rejects_openrouter_auto_and_held_out_split(tmp_path: Path) -> None:
    base = json.loads(Path("configs/m0_smoke.json").read_text(encoding="utf-8"))

    bad_agent = dict(base, agent_llm="openrouter/auto")
    bad_agent_path = tmp_path / "bad_agent.json"
    bad_agent_path.write_text(json.dumps(bad_agent), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        load_run_config(bad_agent_path)

    bad_user = dict(base, user_llm="openrouter/auto")
    bad_user_path = tmp_path / "bad_user.json"
    bad_user_path.write_text(json.dumps(bad_user), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        load_run_config(bad_user_path)

    held_out_cfg = dict(base, split="held_out")
    held_out_path = tmp_path / "held_out.json"
    held_out_path.write_text(json.dumps(held_out_cfg), encoding="utf-8")
    with pytest.raises(HeldOutFirewallError):
        load_run_config(held_out_path)


def test_budget_guard_tracks_agent_and_user_spend_and_blocks_overrun() -> None:
    guard = BudgetGuard(
        max_run_cost_usd=Decimal("2.00"),
        project_cost_ceiling_usd=Decimal("20.00"),
    )
    guard.check_budget()
    guard.record_usage("agent", prompt_tokens=1000, completion_tokens=200, cost_usd=Decimal("1.25"))
    guard.record_usage("user", prompt_tokens=500, completion_tokens=100, cost_usd=Decimal("0.75"))
    assert guard.total_cost_usd == Decimal("2.00")

    with pytest.raises(BudgetExceededError):
        guard.check_budget()
    assert guard.budget_exceeded is True

    guard2 = BudgetGuard(
        max_run_cost_usd=Decimal("5.00"),
        project_cost_ceiling_usd=Decimal("1.50"),
    )
    assert guard2.effective_ceiling_usd == Decimal("1.50")
    with pytest.raises(BudgetExceededError):
        guard2.record_usage(
            "agent", prompt_tokens=10, completion_tokens=10, cost_usd=Decimal("1.51")
        )


def test_openrouter_model_check_parses_pricing_and_candidates() -> None:
    sample_payload = {
        "data": [
            {
                "id": "qwen/qwen3.7-flash",
                "supported_parameters": ["tools", "temperature"],
                "pricing": {"prompt": "0.00000003", "completion": "0.00000013"},
            },
            {
                "id": "google/gemini-2.5-flash",
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0.0000003", "completion": "0.0000025"},
            },
            {
                "id": "qwen/qwen3.7-plus",
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0.0000004", "completion": "0.0000012"},
            },
        ]
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=sample_payload))
    with httpx.Client(transport=transport) as client:
        infos = check_openrouter_models(
            [
                "openrouter/qwen/qwen3.7-flash",
                "openrouter/google/gemini-2.5-flash",
                "openrouter/qwen/missing-model",
            ],
            client=client,
        )

    qwen = infos["openrouter/qwen/qwen3.7-flash"]
    assert qwen.available is True
    assert qwen.supports_tools is True
    assert qwen.prompt_price_per_1m == Decimal("0.030000")
    assert qwen.completion_price_per_1m == Decimal("0.130000")

    missing = infos["openrouter/qwen/missing-model"]
    assert missing.available is False
    assert "qwen/qwen3.7-flash" in missing.matching_candidates
