"""Offline tests for RunConfig, BudgetGuard, and OpenRouter model catalog parsing."""

from __future__ import annotations

import copy
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from eval_harness.budget import BudgetExceededError, BudgetGuard
from eval_harness.config import build_agent_llm_args, build_user_llm_args, load_run_config
from eval_harness.openrouter import check_openrouter_models
from eval_harness.splits import HeldOutFirewallError


def test_committed_m0_smoke_config_loads_and_validates() -> None:
    cfg = load_run_config(Path("configs/m0_smoke.json"))
    assert cfg.domain == "banking_knowledge"
    assert cfg.retrieval_config == "bm25"
    assert cfg.role == "candidate_eval"
    assert cfg.split == "smoke"
    assert cfg.num_trials == 1
    assert cfg.agent_llm == "openrouter/qwen/qwen3.7-flash"
    assert cfg.user_llm == "openrouter/openai/gpt-5-nano"
    assert cfg.user_llm_args == {}
    assert build_user_llm_args(cfg) == {"temperature": 0.0}
    assert cfg.budget.max_run_cost_usd == Decimal("2.00")
    assert cfg.budget.project_cost_ceiling_usd == Decimal("20.00")


def test_committed_m1_dev_configs_and_user_llm_args_handling(tmp_path: Path) -> None:
    b0_cfg = load_run_config(Path("configs/m1_dev_b0_bm25.json"))
    assert b0_cfg.split == "dev"
    assert b0_cfg.retrieval_config == "bm25"
    assert b0_cfg.role == "candidate_eval"
    assert b0_cfg.user_llm == "openrouter/openai/gpt-4.1-mini"
    assert b0_cfg.user_llm_args == {"temperature": 0.0}
    assert b0_cfg.budget.max_run_cost_usd == Decimal("3.00")
    assert build_user_llm_args(b0_cfg) == {"temperature": 0.0}

    oracle_cfg = load_run_config(Path("configs/m1_dev_oracle_golden.json"))
    assert oracle_cfg.split == "dev"
    assert oracle_cfg.retrieval_config == "golden_retrieval"
    assert oracle_cfg.role == "diagnostic_oracle"
    assert oracle_cfg.user_llm == "openrouter/openai/gpt-4.1-mini"
    assert build_user_llm_args(oracle_cfg, {"top_p": 0.9}) == {
        "temperature": 0.0,
        "top_p": 0.9,
    }

    # Verify reasoning_effort suppresses auto-injected temperature and sets drop_params=True
    reasoning_raw = json.loads(Path("configs/m1_dev_b0_bm25.json").read_text(encoding="utf-8"))
    reasoning_raw["user_llm"] = "openrouter/openai/gpt-5-nano"
    reasoning_raw["user_llm_args"] = {"reasoning_effort": "low"}
    reasoning_path = tmp_path / "reasoning_cfg.json"
    reasoning_path.write_text(json.dumps(reasoning_raw), encoding="utf-8")
    reasoning_cfg = load_run_config(reasoning_path)
    resolved_reasoning = build_user_llm_args(reasoning_cfg)
    assert resolved_reasoning == {"reasoning_effort": "low", "drop_params": True}
    assert "temperature" not in resolved_reasoning
    assert build_user_llm_args(reasoning_cfg, {"reasoning_effort": None, "top_p": 0.9}) == {
        "top_p": 0.9,
        "temperature": 0.0,
    }

    bad_oracle = json.loads(Path("configs/m1_dev_oracle_golden.json").read_text(encoding="utf-8"))
    bad_oracle["role"] = "candidate_eval"
    bad_oracle_path = tmp_path / "bad_oracle.json"
    bad_oracle_path.write_text(json.dumps(bad_oracle), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostic_oracle"):
        load_run_config(bad_oracle_path)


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
                "id": "openai/gpt-5-nano",
                "supported_parameters": ["tools"],
                "pricing": {"prompt": "0.00000005", "completion": "0.0000004"},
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
                "openrouter/openai/gpt-5-nano",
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


def test_committed_m2_ablation_configs_validate_control_variables_and_isolation() -> None:
    b1 = load_run_config(Path("configs/m2_dev_b1_tool_guard.json"))
    b2 = load_run_config(Path("configs/m2_dev_b2_search_breaker.json"))
    b3 = load_run_config(Path("configs/m2_dev_b3_bm25_grep.json"))
    b4 = load_run_config(Path("configs/m2_dev_b4_combined.json"))

    for cfg in (b1, b2, b3, b4):
        assert cfg.split == "dev"
        assert cfg.num_trials == 1
        assert cfg.seed == 42
        assert cfg.max_turns == 20
        assert cfg.agent_llm == "openrouter/qwen/qwen3.7-flash"
        assert cfg.user_llm == "openrouter/openai/gpt-4.1-mini"
        assert cfg.user_llm_args == {"temperature": 0.0}
        assert cfg.budget.max_run_cost_usd == Decimal("2.00")

    assert b1.retrieval_config == "bm25"
    assert b1.agent_features.tool_protocol_grounding is True
    assert b1.agent_features.unknown_tool_recovery is True
    assert b1.agent_features.un_unlocked_tool_guard is True
    assert b1.agent_features.duplicate_mutating_guard is True
    assert b1.agent_features.duplicate_search_blocker is False
    assert b1.agent_features.consecutive_search_cap == 0

    assert b2.retrieval_config == "bm25"
    assert b2.agent_features.tool_protocol_grounding is False
    assert b2.agent_features.unknown_tool_recovery is False
    assert b2.agent_features.duplicate_search_blocker is True
    assert b2.agent_features.consecutive_search_cap == 4

    assert b3.retrieval_config == "bm25_grep"
    assert b3.agent_features.tool_protocol_grounding is False
    assert b3.agent_features.has_any_guardrail is False

    assert b4.retrieval_config == "bm25_grep"
    assert b4.agent_features.tool_protocol_grounding is False
    assert b4.agent_features.unknown_tool_recovery is False
    assert b4.agent_features.un_unlocked_tool_guard is False
    assert b4.agent_features.duplicate_mutating_guard is False
    assert b4.agent_features.duplicate_search_blocker is True
    assert b4.agent_features.consecutive_search_cap == 4


def test_committed_m25_configs_and_orchestrator_max_steps_validation(tmp_path: Path) -> None:
    b0_40 = load_run_config(Path("configs/m25_dev_b0_40turns.json"))
    b5 = load_run_config(Path("configs/m25_dev_b5_refined.json"))

    for cfg in (b0_40, b5):
        assert cfg.retrieval_config == "bm25"
        assert cfg.split == "dev"
        assert cfg.num_trials == 1
        assert cfg.seed == 42
        assert cfg.max_turns == 40
        assert cfg.orchestrator_max_steps == 200
        assert cfg.agent_llm == "openrouter/qwen/qwen3.7-flash"
        assert cfg.user_llm == "openrouter/openai/gpt-4.1-mini"
        assert cfg.user_llm_args == {"temperature": 0.0}
        assert cfg.budget.max_run_cost_usd == Decimal("2.00")

    assert b0_40.agent_features.tool_protocol_grounding is False
    assert b0_40.agent_features.has_any_guardrail is False

    assert b5.agent_features.tool_protocol_grounding is False
    assert b5.agent_features.unknown_tool_recovery is True
    assert b5.agent_features.un_unlocked_tool_guard is True
    assert b5.agent_features.duplicate_mutating_guard is True
    assert b5.agent_features.duplicate_search_blocker is True
    assert b5.agent_features.consecutive_search_cap == 4
    assert b5.agent_features.search_cap_backoff_blocks == 2

    # Omitting orchestrator_max_steps defaults to upstream tau2 DEFAULT_MAX_STEPS (200)
    m1_b0 = load_run_config(Path("configs/m1_dev_b0_bm25.json"))
    assert m1_b0.orchestrator_max_steps == 200

    bad_steps = json.loads(Path("configs/m25_dev_b5_refined.json").read_text(encoding="utf-8"))
    bad_steps["orchestrator_max_steps"] = 0
    bad_steps_path = tmp_path / "bad_steps.json"
    bad_steps_path.write_text(json.dumps(bad_steps), encoding="utf-8")
    with pytest.raises(ValueError, match="orchestrator_max_steps"):
        load_run_config(bad_steps_path)


def test_committed_m26_haiku_configs_and_openrouter_long_context_parsing() -> None:
    precheck = load_run_config(Path("configs/m26_haiku_precheck.json"))
    h0 = load_run_config(Path("configs/m26_dev_h0_haiku_baseline.json"))
    h1 = load_run_config(Path("configs/m26_dev_h1_haiku_b5plus.json"))

    assert precheck.role == "calibration"
    assert precheck.budget.max_run_cost_usd == Decimal("1.00")
    assert h0.role == "candidate_eval"
    assert h1.role == "candidate_eval"

    for cfg in (precheck, h0, h1):
        assert cfg.split == "dev"
        assert cfg.retrieval_config == "bm25"
        assert cfg.num_trials == 1
        assert cfg.seed == 42
        assert cfg.max_turns == 40
        assert cfg.orchestrator_max_steps == 200
        assert cfg.agent_llm == "openrouter/anthropic/claude-haiku-5.5"
        assert cfg.agent_temperature is None
        assert cfg.agent_llm_args == {"reasoning_effort": "low"}
        assert cfg.user_llm == "openrouter/openai/gpt-4.1-mini"
        assert cfg.user_llm_args == {"temperature": 0.0}
        assert build_agent_llm_args(cfg, {"top_p": 0.9, "top_k": 50}) == dict(cfg.agent_llm_args)

    assert h0.agent_features.has_any_guardrail is False
    assert h0.agent_features.tool_protocol_grounding is False

    for guarded in (precheck, h1):
        assert guarded.agent_features.tool_protocol_grounding is False
        assert guarded.agent_features.unknown_tool_recovery is True
        assert guarded.agent_features.un_unlocked_tool_guard is True
        assert guarded.agent_features.duplicate_mutating_guard is True
        assert guarded.agent_features.duplicate_search_blocker is True
        assert guarded.agent_features.consecutive_search_cap == 4
        assert guarded.agent_features.search_cap_backoff_blocks == 2
        assert guarded.agent_features.ungrounded_timestamp_guard is True

    sample_payload = {
        "data": [
            {
                "id": "anthropic/claude-haiku-5.5",
                "supported_parameters": ["reasoning", "reasoning_effort", "tools"],
                "pricing": {
                    "prompt": "0.0000001",
                    "completion": "0.0000005",
                    "overrides": [{"min_prompt_tokens": 100000, "prompt": "0.0000005"}],
                },
            }
        ]
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=sample_payload))
    with httpx.Client(transport=transport) as client:
        infos = check_openrouter_models(
            ["openrouter/anthropic/claude-haiku-5.5"],
            client=client,
        )
    haiku = infos["openrouter/anthropic/claude-haiku-5.5"]
    assert haiku.available is True
    assert haiku.supports_tools is True
    assert haiku.prompt_price_per_1m == Decimal("0.1000000")
    assert haiku.completion_price_per_1m == Decimal("0.5000000")
    assert haiku.long_context_threshold_tokens == 100000
    assert "reasoning_effort" in haiku.supported_parameters


def test_committed_m27_h1_medium_config_matches_m26_h1_except_reasoning_effort_and_cap() -> None:
    h1_low_path = Path("configs/m26_dev_h1_haiku_b5plus.json")
    h1_medium_path = Path("configs/m27_dev_h1_haiku_medium.json")

    h1_low_raw = json.loads(h1_low_path.read_text(encoding="utf-8"))
    h1_medium_raw = json.loads(h1_medium_path.read_text(encoding="utf-8"))

    assert h1_medium_raw["agent_llm_args"] == {"reasoning_effort": "medium"}
    assert h1_medium_raw["budget"]["max_run_cost_usd"] == "2.00"

    # Normalizing reasoning_effort and max_run_cost_usd must yield exact JSON parity.
    normalized_medium = copy.deepcopy(h1_medium_raw)
    normalized_medium["agent_llm_args"]["reasoning_effort"] = h1_low_raw["agent_llm_args"][
        "reasoning_effort"
    ]
    normalized_medium["budget"]["max_run_cost_usd"] = h1_low_raw["budget"]["max_run_cost_usd"]
    assert normalized_medium == h1_low_raw

    h1_low = load_run_config(h1_low_path)
    h1_medium = load_run_config(h1_medium_path)
    assert h1_medium.agent_llm_args == {"reasoning_effort": "medium"}
    assert h1_medium.budget.max_run_cost_usd == Decimal("2.00")
    assert build_agent_llm_args(h1_medium, {"top_p": 0.9, "top_k": 50}) == {
        "reasoning_effort": "medium"
    }
    assert h1_medium.agent_features == h1_low.agent_features
    assert h1_medium.agent_llm == h1_low.agent_llm
    assert h1_medium.agent_temperature is None
    assert h1_medium.user_llm == h1_low.user_llm
    assert h1_medium.user_llm_args == h1_low.user_llm_args
    assert h1_medium.retrieval_config == h1_low.retrieval_config
    assert h1_medium.split == h1_low.split
    assert h1_medium.num_trials == h1_low.num_trials
    assert h1_medium.seed == h1_low.seed
    assert h1_medium.max_turns == h1_low.max_turns
    assert h1_medium.orchestrator_max_steps == h1_low.orchestrator_max_steps


def test_committed_m28_oracle_config_and_qwen_embeddings_validation(tmp_path: Path) -> None:
    h1_low_path = Path("configs/m26_dev_h1_haiku_b5plus.json")
    oracle_path = Path("configs/m28_dev_h1_oracle_golden.json")

    h1_low_raw = json.loads(h1_low_path.read_text(encoding="utf-8"))
    oracle_raw = json.loads(oracle_path.read_text(encoding="utf-8"))

    assert oracle_raw["retrieval_config"] == "golden_retrieval"
    assert oracle_raw["role"] == "diagnostic_oracle"
    assert oracle_raw["budget"]["max_run_cost_usd"] == "2.00"

    normalized_oracle = copy.deepcopy(oracle_raw)
    normalized_oracle["retrieval_config"] = h1_low_raw["retrieval_config"]
    normalized_oracle["role"] = h1_low_raw["role"]
    normalized_oracle["budget"]["max_run_cost_usd"] = h1_low_raw["budget"]["max_run_cost_usd"]
    assert normalized_oracle == h1_low_raw

    oracle_cfg = load_run_config(oracle_path)
    assert oracle_cfg.retrieval_config == "golden_retrieval"
    assert oracle_cfg.role == "diagnostic_oracle"
    assert oracle_cfg.budget.max_run_cost_usd == Decimal("2.00")

    bad_oracle_raw = copy.deepcopy(oracle_raw)
    bad_oracle_raw["role"] = "candidate_eval"
    bad_oracle_path = tmp_path / "bad_oracle.json"
    bad_oracle_path.write_text(json.dumps(bad_oracle_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostic_oracle"):
        load_run_config(bad_oracle_path)

    for allowed_retrieval in ("qwen_embeddings", "qwen_embeddings_grep"):
        cfg_raw = copy.deepcopy(h1_low_raw)
        cfg_raw["retrieval_config"] = allowed_retrieval
        cfg_raw["budget"]["max_run_cost_usd"] = "2.00"
        cfg_path = tmp_path / f"{allowed_retrieval}.json"
        cfg_path.write_text(json.dumps(cfg_raw), encoding="utf-8")
        loaded = load_run_config(cfg_path)
        assert loaded.retrieval_config == allowed_retrieval
        assert loaded.role == "candidate_eval"

    for disallowed in (
        "qwen_embeddings_reranker",
        "qwen_embeddings_reranker_grep",
        "openai_embeddings",
        "openai_embeddings_grep",
        "openai_embeddings_reranker",
    ):
        bad_raw = copy.deepcopy(h1_low_raw)
        bad_raw["retrieval_config"] = disallowed
        bad_path = tmp_path / f"{disallowed}.json"
        bad_path.write_text(json.dumps(bad_raw), encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported retrieval_config"):
            load_run_config(bad_path)


def test_committed_m28_h2_and_h3_configs_match_m26_h1_controls() -> None:
    h1_low_path = Path("configs/m26_dev_h1_haiku_b5plus.json")
    h1_low_raw = json.loads(h1_low_path.read_text(encoding="utf-8"))
    h1_low = load_run_config(h1_low_path)

    expected = [
        (Path("configs/m28_dev_h2_dense.json"), "qwen_embeddings"),
        (Path("configs/m28_dev_h3_dense_grep.json"), "qwen_embeddings_grep"),
    ]
    for cfg_path, retrieval_name in expected:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert raw["retrieval_config"] == retrieval_name
        assert raw["role"] == "candidate_eval"
        assert raw["budget"]["max_run_cost_usd"] == "2.00"

        normalized = copy.deepcopy(raw)
        normalized["retrieval_config"] = h1_low_raw["retrieval_config"]
        normalized["budget"]["max_run_cost_usd"] = h1_low_raw["budget"]["max_run_cost_usd"]
        assert normalized == h1_low_raw

        loaded = load_run_config(cfg_path)
        assert loaded.retrieval_config == retrieval_name
        assert loaded.role == "candidate_eval"
        assert loaded.budget.max_run_cost_usd == Decimal("2.00")
        assert loaded.agent_features == h1_low.agent_features
        assert loaded.agent_llm == h1_low.agent_llm
        assert loaded.agent_temperature is None
        assert loaded.agent_llm_args == h1_low.agent_llm_args
        assert loaded.user_llm == h1_low.user_llm
        assert loaded.user_llm_args == h1_low.user_llm_args
        assert loaded.split == "dev"
        assert loaded.num_trials == 1
        assert loaded.seed == 42
        assert loaded.max_turns == 40
        assert loaded.orchestrator_max_steps == 200


def test_committed_m3_held_out_configs_require_explicit_unlock_and_preserve_parity(
    tmp_path: Path,
) -> None:
    h0_dev_path = Path("configs/m26_dev_h0_haiku_baseline.json")
    h2_dev_path = Path("configs/m28_dev_h2_dense.json")
    h0_m3_path = Path("configs/m3_held_out_h0_baseline.json")
    h2_m3_path = Path("configs/m3_held_out_h2_dense_guarded.json")

    for m3_path in (h0_m3_path, h2_m3_path):
        with pytest.raises(HeldOutFirewallError):
            load_run_config(m3_path)

    dev_raw = json.loads(h0_dev_path.read_text(encoding="utf-8"))
    no_opt_in_held_out = dict(dev_raw, split="held_out")
    no_opt_in_path = tmp_path / "held_out_no_opt_in.json"
    no_opt_in_path.write_text(json.dumps(no_opt_in_held_out), encoding="utf-8")
    with pytest.raises(HeldOutFirewallError):
        load_run_config(no_opt_in_path, confirm_frozen_held_out_eval=True)

    bad_dev_opt_in = dict(dev_raw, allow_held_out_eval=True)
    bad_dev_path = tmp_path / "dev_with_opt_in.json"
    bad_dev_path.write_text(json.dumps(bad_dev_opt_in), encoding="utf-8")
    with pytest.raises(ValueError, match="only permitted when split='held_out'"):
        load_run_config(bad_dev_path, confirm_frozen_held_out_eval=True)

    pairs = [
        (h0_dev_path, h0_m3_path, "bm25", "6.00"),
        (h2_dev_path, h2_m3_path, "qwen_embeddings", "5.00"),
    ]
    for dev_path, m3_path, expected_retrieval, expected_cap in pairs:
        dev_raw = json.loads(dev_path.read_text(encoding="utf-8"))
        m3_raw = json.loads(m3_path.read_text(encoding="utf-8"))
        assert m3_raw["split"] == "held_out"
        assert m3_raw["allow_held_out_eval"] is True
        assert m3_raw["num_trials"] == 4
        assert m3_raw["seed"] == 42
        assert m3_raw["budget"]["max_run_cost_usd"] == expected_cap
        assert m3_raw["budget"]["project_cost_ceiling_usd"] == "20.00"

        normalized = copy.deepcopy(m3_raw)
        normalized["split"] = dev_raw["split"]
        normalized.pop("allow_held_out_eval")
        normalized["num_trials"] = dev_raw["num_trials"]
        normalized["budget"]["max_run_cost_usd"] = dev_raw["budget"]["max_run_cost_usd"]
        assert normalized == dev_raw

        dev_cfg = load_run_config(dev_path)
        m3_cfg = load_run_config(m3_path, confirm_frozen_held_out_eval=True)
        assert m3_cfg.split == "held_out"
        assert m3_cfg.allow_held_out_eval is True
        assert m3_cfg.retrieval_config == expected_retrieval
        assert m3_cfg.num_trials == 4
        assert m3_cfg.seed == 42
        assert m3_cfg.budget.max_run_cost_usd == Decimal(expected_cap)
        assert m3_cfg.agent_llm == dev_cfg.agent_llm
        assert m3_cfg.agent_temperature is None
        assert m3_cfg.agent_llm_args == dev_cfg.agent_llm_args
        assert m3_cfg.user_llm == dev_cfg.user_llm
        assert m3_cfg.user_llm_args == dev_cfg.user_llm_args
        assert m3_cfg.max_turns == dev_cfg.max_turns == 40
        assert m3_cfg.orchestrator_max_steps == dev_cfg.orchestrator_max_steps == 200
        assert m3_cfg.agent_features == dev_cfg.agent_features
