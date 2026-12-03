"""Offline tests for diagnostics analyzer, resumable runner, and oracle comparison."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from eval_harness.budget import BudgetGuard
from eval_harness.config import load_run_config
from eval_harness.diagnostics import (
    analyze_run_dir,
    analyze_task_trace,
    compare_bm25_and_oracle,
    compare_multi_trial_runs,
    compute_pass_hat_k,
    compute_percentile,
    compute_wilson_ci_95,
    extract_kb_retrieved_doc_ids,
    summary_to_dict,
)
from eval_harness.manifest import (
    RunManifest,
    TaskTraceRecord,
    ToolCallRecord,
    write_manifest,
    write_task_trace,
)
from eval_harness.openrouter import ModelInfo
from eval_harness.runner import (
    TaskExecutionResult,
    _extract_user_usage_and_cost,
    _run_eval_batch,
    select_execution_task_ids,
)
from eval_harness.splits import HeldOutFirewallError, load_task_splits, select_task_ids


def _make_trace(
    task_id: str,
    *,
    passed: bool,
    latency_ms: float,
    tool_calls: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    stopped_reason: str | None = None,
    termination_reason: str = "TerminationReason.USER_STOP",
    reward_basis: str = "DB",
    error: str | None = None,
    agent_prompt: int = 1000,
    agent_completion: int = 100,
    user_prompt: int = 400,
    user_completion: int = 80,
    agent_cost: str = "0.001000",
    user_cost: str = "0.000500",
) -> dict[str, Any]:
    total_cost = Decimal(agent_cost) + Decimal(user_cost)
    return {
        "task_id": task_id,
        "passed": passed,
        "reward": 1.0 if passed else 0.0,
        "reward_breakdown": {reward_basis: 1.0 if passed else 0.0},
        "termination_reason": termination_reason,
        "agent_turns": 5,
        "stopped_reason": stopped_reason,
        "tool_calls": tool_calls,
        "latency_ms": latency_ms,
        "tokens": {
            "agent_prompt": agent_prompt,
            "agent_completion": agent_completion,
            "user_prompt": user_prompt,
            "user_completion": user_completion,
            "total": agent_prompt + agent_completion + user_prompt + user_completion,
        },
        "cost_breakdown": {
            "agent_usd": agent_cost,
            "user_usd": user_cost,
        },
        "estimated_cost_usd": float(total_cost),
        "error": error,
        "messages": messages,
    }


def test_diagnostics_extracts_kb_recall_signals_and_percentiles(tmp_path: Path) -> None:
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "task_001.json").write_text(
        json.dumps({"id": "task_001", "required_documents": ["doc_a", "doc_b"]}),
        encoding="utf-8",
    )
    (tasks_dir / "task_002.json").write_text(
        json.dumps({"id": "task_002", "required_documents": ["doc_c"]}),
        encoding="utf-8",
    )

    trace_001 = _make_trace(
        "task_001",
        passed=False,
        latency_ms=1000.0,
        stopped_reason="max_turns_reached",
        tool_calls=[
            {"id": "tc1", "name": "KB_search", "arguments": {"query": "Fee   Waiver"}, "turn": 1},
            {"id": "tc2", "name": "KB_search", "arguments": {"query": "fee waiver"}, "turn": 2},
            {
                "id": "tc3",
                "name": "call_discoverable_agent_tool",
                "arguments": {"agent_tool_name": "waive_fee_1111"},
                "turn": 3,
            },
            {
                "id": "tc4",
                "name": "open_bank_account_4821",
                "arguments": {"user_id": "u1"},
                "turn": 4,
            },
        ],
        messages=[
            {
                "id": "tc1",
                "role": "tool",
                "content": "1. Doc A\n   ID: doc_a\n   Score: 10.0\n   Content: ...",
            },
            {
                "id": "tc3",
                "role": "tool",
                "content": "Error: Tool 'waive_fee_1111' has not been unlocked.",
            },
        ],
    )
    trace_002 = _make_trace(
        "task_002",
        passed=False,
        latency_ms=3000.0,
        tool_calls=[
            {"id": "tc_k", "name": "KB_search", "arguments": {"query": "doc c"}, "turn": 1},
        ],
        messages=[
            {
                "id": "tc_k",
                "role": "tool",
                "content": "1. Doc C\n   ID: doc_c\n   Score: 12.0\n   Content: ...",
            },
        ],
    )

    assert extract_kb_retrieved_doc_ids(trace_001) == {"doc_a"}
    diag_001 = analyze_task_trace(trace_001, required_documents=["doc_a", "doc_b"])
    assert diag_001.doc_recall == pytest.approx(0.5)
    assert diag_001.missing_required_docs == ("doc_b",)
    assert diag_001.signals.duplicate_consecutive_kb_searches == 1
    assert diag_001.signals.un_unlocked_discoverable_calls == 1
    assert diag_001.signals.direct_discoverable_tool_calls == 1
    assert diag_001.signals.hit_max_turns is True

    diag_002 = analyze_task_trace(trace_002, required_documents=["doc_c"])
    assert diag_002.doc_recall == pytest.approx(1.0)
    assert diag_002.signals.premature_stop_zero_mutating_calls is True

    run_dir = tmp_path / "bm25_run"
    write_manifest(
        run_dir,
        RunManifest(
            schema_version="1.0",
            run_id="bm25_run",
            created_at_utc="2026-11-28T00:00:00+00:00",
            git_commit="abc",
            tau2_version="1.0.1",
            tau2_commit="def",
            domain="banking_knowledge",
            retrieval_config="bm25",
            split="dev",
            seed=42,
            num_trials=1,
            agent_llm="openrouter/qwen/qwen3.7-flash",
            user_llm="openrouter/openai/gpt-5-nano",
            max_turns=20,
            max_run_cost_usd=3.0,
            project_cost_ceiling_usd=20.0,
            task_ids=["task_001", "task_002"],
            tasks_completed=2,
            tasks_passed=0,
            total_tokens=3160,
            total_estimated_cost_usd=0.003,
            budget_exceeded=False,
            results=[],
            role="candidate_eval",
            tasks_scheduled=2,
        ),
    )
    write_task_trace(run_dir, "task_001", trace_001)
    write_task_trace(run_dir, "task_002", trace_002)

    summary = analyze_run_dir(run_dir, tasks_dir=tasks_dir)
    assert summary.pass_at_1_str == "0/2"
    assert summary.p50_latency_ms == 2000.0
    assert summary.mean_tool_calls == 2.5
    assert summary.total_cost_usd == Decimal("0.003000")
    assert summary.mean_doc_recall == pytest.approx(0.75)
    assert summary.micro_doc_recall == pytest.approx(2 / 3, rel=1e-4)
    assert summary.tasks_with_duplicate_kb_search == 1
    assert summary.tasks_with_direct_discoverable_call == 1
    assert summary.tasks_with_un_unlocked_discoverable_call == 1
    assert summary.tasks_hit_max_turns == 1
    assert summary.tasks_premature_stop_zero_mutating == 1


def test_diagnostics_oracle_matrix_and_held_out_firewall(tmp_path: Path) -> None:
    def _build_run(name: str, retrieval: str, role: str, outcomes: dict[str, bool]) -> Path:
        run_dir = tmp_path / name
        write_manifest(
            run_dir,
            RunManifest(
                schema_version="1.0",
                run_id=name,
                created_at_utc="2026-11-28T00:00:00+00:00",
                git_commit="abc",
                tau2_version="1.0.1",
                tau2_commit="def",
                domain="banking_knowledge",
                retrieval_config=retrieval,
                split="dev",
                seed=42,
                num_trials=1,
                agent_llm="openrouter/qwen/qwen3.7-flash",
                user_llm="openrouter/openai/gpt-5-nano",
                max_turns=20,
                max_run_cost_usd=3.0,
                project_cost_ceiling_usd=20.0,
                task_ids=list(outcomes.keys()),
                tasks_completed=len(outcomes),
                tasks_passed=sum(1 for v in outcomes.values() if v),
                total_tokens=400,
                total_estimated_cost_usd=0.001,
                budget_exceeded=False,
                results=[],
                role=role,
                tasks_scheduled=len(outcomes),
            ),
        )
        for tid, ok in outcomes.items():
            write_task_trace(
                run_dir,
                tid,
                _make_trace(tid, passed=ok, latency_ms=100.0, tool_calls=[], messages=[]),
            )
        return run_dir

    bm25_dir = _build_run(
        "bm25",
        "bm25",
        "candidate_eval",
        {"t1": True, "t2": False, "t3": False, "t4": True},
    )
    oracle_dir = _build_run(
        "oracle",
        "golden_retrieval",
        "diagnostic_oracle",
        {"t1": True, "t2": True, "t3": False, "t4": False},
    )
    matrix = compare_bm25_and_oracle(analyze_run_dir(bm25_dir), analyze_run_dir(oracle_dir))
    assert matrix.passed_both == ("t1",)
    assert matrix.passed_golden_only == ("t2",)
    assert matrix.failed_both == ("t3",)
    assert matrix.passed_bm25_only == ("t4",)

    held_out_dir = tmp_path / "held_out_run"
    write_manifest(
        held_out_dir,
        RunManifest(
            schema_version="1.0",
            run_id="held_out_run",
            created_at_utc="2026-11-28T00:00:00+00:00",
            git_commit="abc",
            tau2_version="1.0.1",
            tau2_commit="def",
            domain="banking_knowledge",
            retrieval_config="bm25",
            split="held_out",
            seed=42,
            num_trials=1,
            agent_llm="openrouter/qwen/qwen3.7-flash",
            user_llm="openrouter/openai/gpt-5-nano",
            max_turns=20,
            max_run_cost_usd=3.0,
            project_cost_ceiling_usd=20.0,
            task_ids=[],
            tasks_completed=0,
            tasks_passed=0,
            total_tokens=0,
            total_estimated_cost_usd=0.0,
            budget_exceeded=False,
            results=[],
        ),
    )
    with pytest.raises(HeldOutFirewallError):
        analyze_run_dir(held_out_dir)


def test_resumable_runner_skips_completed_retries_errors_and_enforces_firewall(
    tmp_path: Path,
) -> None:
    split_manifest = load_task_splits(Path("configs/task_splits.json"))
    smoke_ids = select_task_ids(split_manifest, "smoke")
    held_out_id = split_manifest.splits["held_out"][0]

    with pytest.raises(HeldOutFirewallError):
        select_execution_task_ids(smoke_ids, [held_out_id], split_manifest=split_manifest)
    assert select_execution_task_ids(smoke_ids, ["task_098", "task_034"]) == [
        "task_098",
        "task_034",
    ]

    cfg = load_run_config(Path("configs/m1_dev_b0_bm25.json"))
    model_infos = {
        cfg.agent_llm: ModelInfo(
            slug=cfg.agent_llm,
            openrouter_id="qwen/qwen3.7-flash",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.05"),
            completion_price_per_1m=Decimal("0.20"),
        ),
        cfg.user_llm: ModelInfo(
            slug=cfg.user_llm,
            openrouter_id="openai/gpt-4.1-mini",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.40"),
            completion_price_per_1m=Decimal("1.60"),
        ),
    }

    calls_attempt_1: list[str] = []

    def _exec_attempt_1(task_id: str, guard: BudgetGuard) -> TaskExecutionResult:
        calls_attempt_1.append(task_id)
        if task_id == "task_034":
            guard.record_usage("agent", 100, 20, Decimal("0.001000"))
            guard.record_usage("user", 50, 10, Decimal("0.000500"))
            trace = _make_trace(
                task_id,
                passed=True,
                latency_ms=150.0,
                tool_calls=[],
                messages=[],
                agent_prompt=100,
                agent_completion=20,
                user_prompt=50,
                user_completion=10,
                agent_cost="0.001000",
                user_cost="0.000500",
            )
            return TaskExecutionResult(
                record=TaskTraceRecord(
                    task_id=task_id,
                    passed=True,
                    reward=1.0,
                    reward_breakdown={"ACTION": 1.0},
                    termination_reason="user_stop",
                    agent_turns=3,
                    stopped_reason=None,
                    tool_calls=[ToolCallRecord(id="1", name="KB_search", arguments={}, turn=1)],
                    latency_ms=150.0,
                    agent_prompt_tokens=100,
                    agent_completion_tokens=20,
                    user_prompt_tokens=50,
                    user_completion_tokens=10,
                    total_tokens=180,
                    estimated_cost_usd=0.0015,
                    error=None,
                ),
                trace_payload=trace,
            )

        trace_err = _make_trace(
            task_id,
            passed=False,
            latency_ms=50.0,
            tool_calls=[],
            messages=[],
            error="TransientTimeout",
            agent_prompt=0,
            agent_completion=0,
            user_prompt=0,
            user_completion=0,
            agent_cost="0",
            user_cost="0",
        )
        return TaskExecutionResult(
            record=TaskTraceRecord(
                task_id=task_id,
                passed=False,
                reward=0.0,
                reward_breakdown={},
                termination_reason="error",
                agent_turns=0,
                stopped_reason=None,
                tool_calls=[],
                latency_ms=50.0,
                agent_prompt_tokens=0,
                agent_completion_tokens=0,
                user_prompt_tokens=0,
                user_completion_tokens=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                error="TransientTimeout",
            ),
            trace_payload=trace_err,
        )

    run_dir, manifest_1 = _run_eval_batch(
        repo_root=Path("."),
        run_config=cfg,
        task_ids=["task_034", "task_098"],
        model_infos=model_infos,
        output_dir=tmp_path,
        run_id="resume_test",
        task_executor=_exec_attempt_1,
    )
    assert calls_attempt_1 == ["task_034", "task_098"]
    assert manifest_1.tasks_completed == 2
    assert manifest_1.tasks_passed == 1

    calls_attempt_2: list[str] = []

    def _exec_attempt_2(task_id: str, guard: BudgetGuard) -> TaskExecutionResult:
        calls_attempt_2.append(task_id)
        guard.record_usage("agent", 200, 40, Decimal("0.002000"))
        trace = _make_trace(
            task_id,
            passed=True,
            latency_ms=200.0,
            tool_calls=[],
            messages=[],
            agent_prompt=200,
            agent_completion=40,
            user_prompt=0,
            user_completion=0,
            agent_cost="0.002000",
            user_cost="0",
        )
        return TaskExecutionResult(
            record=TaskTraceRecord(
                task_id=task_id,
                passed=True,
                reward=1.0,
                reward_breakdown={"DB": 1.0},
                termination_reason="user_stop",
                agent_turns=4,
                stopped_reason=None,
                tool_calls=[],
                latency_ms=200.0,
                agent_prompt_tokens=200,
                agent_completion_tokens=40,
                user_prompt_tokens=0,
                user_completion_tokens=0,
                total_tokens=240,
                estimated_cost_usd=0.002,
                error=None,
            ),
            trace_payload=trace,
        )

    resumed_dir, manifest_2 = _run_eval_batch(
        repo_root=Path("."),
        run_config=cfg,
        task_ids=["task_034", "task_098"],
        model_infos=model_infos,
        output_dir=tmp_path,
        resume_dir=run_dir,
        task_executor=_exec_attempt_2,
    )
    assert resumed_dir == run_dir
    # task_034 was error-free so it was skipped; task_098 had an error so it was retried.
    assert calls_attempt_2 == ["task_098"]
    assert [r.task_id for r in manifest_2.results] == ["task_034", "task_098"]
    assert manifest_2.tasks_passed == 2
    assert manifest_2.tasks_scheduled == 2
    assert manifest_2.total_estimated_cost_usd == pytest.approx(0.0035)
    assert manifest_2.user_llm_args == {"temperature": 0.0}


def test_user_usage_extraction_captures_openrouter_cost_and_cached_tokens() -> None:
    from tau2.data_model.message import UserMessage

    msgs = [
        UserMessage(
            role="user",
            content="Hi",
            cost=0.0,
            usage={"prompt_tokens": 1000, "completion_tokens": 50},
            raw_data={
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "cost": 0.000180,
                    "prompt_tokens_details": {"cached_tokens": 750},
                }
            },
        ),
        UserMessage(
            role="user",
            content="Thanks",
            cost=0.0,
            usage={"prompt_tokens": 500, "completion_tokens": 25},
            raw_data=None,
        ),
    ]
    summary = _extract_user_usage_and_cost(
        msgs,
        user_prompt_rate=Decimal("0.40"),
        user_completion_rate=Decimal("1.60"),
    )
    assert summary.prompt_tokens == 1500
    assert summary.completion_tokens == 75
    assert summary.cached_tokens == 750
    # Turn 1 uses OpenRouter usage.cost (0.000180); Turn 2 falls back to list price:
    # 500*0.40/1e6 + 25*1.60/1e6 = 0.000200 + 0.000040 = 0.000240
    assert summary.actual_billed_cost_usd == Decimal("0.000420")
    # Uncached upper bound across both turns: 1500*0.40/1e6 + 75*1.60/1e6 = 0.000720
    assert summary.uncached_estimated_cost_usd == Decimal("0.000720")


def test_diagnostics_counts_bm25_grep_doc_recall_and_guard_triggers(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "task_010.json").write_text(
        json.dumps({"id": "task_010", "required_documents": ["doc_kb", "doc_grep"]}),
        encoding="utf-8",
    )

    trace_010 = _make_trace(
        "task_010",
        passed=True,
        latency_ms=800.0,
        tool_calls=[
            {"id": "k1", "name": "KB_search", "arguments": {"query": "fee"}, "turn": 1},
            {"id": "g1", "name": "grep", "arguments": {"pattern": "special_code"}, "turn": 2},
        ],
        messages=[
            {
                "role": "tool",
                "id": "k1",
                "content": "1. KB Doc\n   ID: doc_kb\n   Score: 1.0\n   Content: ok",
            },
            {
                "role": "tool",
                "id": "g1",
                "content": "1. Grep Doc\n   ID: doc_grep\n   Score: 2.0000\n   Content: hit",
            },
        ],
    )
    trace_010["tokens"]["agent_cached"] = 700
    trace_010["tokens"]["user_cached"] = 200
    trace_010["tokens"]["total_cached"] = 900
    trace_010["cache_hit_rate_pct"] = 64.29
    trace_010["actual_billed_cost_usd"] = 0.0009
    trace_010["uncached_estimated_cost_usd"] = 0.0015
    trace_010["guard_triggers"] = [
        {
            "turn": 1,
            "guard_type": "direct_unknown_tool",
            "tool_name": "foo_1234",
            "detail": "foo_1234",
            "recovered": True,
        }
    ]

    run_dir = tmp_path / "bm25_grep_run"
    write_task_trace(run_dir, "task_010", trace_010)
    manifest = RunManifest(
        schema_version="1.0",
        run_id="bm25_grep_run",
        created_at_utc="2026-11-29T00:00:00Z",
        git_commit="abc",
        tau2_version="1.0.1",
        tau2_commit="def",
        domain="banking_knowledge",
        retrieval_config="bm25_grep",
        split="dev",
        seed=42,
        num_trials=1,
        agent_llm="openrouter/qwen/qwen3.7-flash",
        user_llm="openrouter/openai/gpt-4.1-mini",
        max_turns=20,
        max_run_cost_usd=2.0,
        project_cost_ceiling_usd=20.0,
        task_ids=["task_010"],
        tasks_completed=1,
        tasks_passed=1,
        total_tokens=1580,
        total_estimated_cost_usd=0.0009,
        budget_exceeded=False,
        results=[],
    )
    write_manifest(run_dir, manifest)

    summary = analyze_run_dir(run_dir, tasks_dir=tasks_dir)
    assert summary.mean_doc_recall == pytest.approx(1.0)
    assert summary.micro_doc_recall == pytest.approx(1.0)
    assert summary.tasks_with_direct_discoverable_call == 0
    assert summary.per_task[0].signals.grep_calls == 1
    assert summary.guard_triggers_total == 1
    assert summary.guard_triggers_recovered == 1
    assert summary.guard_triggers_by_type == {"direct_unknown_tool": 1}
    assert summary.total_cached_tokens == 900
    assert summary.cache_hit_rate_pct == pytest.approx(64.29)
    assert summary.total_actual_billed_cost_usd == Decimal("0.0009")
    assert summary.total_uncached_estimated_cost_usd == Decimal("0.0015")


def test_runner_wires_orchestrator_max_steps_independently_from_max_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from eval_harness.config import bootstrap_runtime_env
    from eval_harness.runner import _build_tau2_task_executor

    bootstrap_runtime_env(Path("."))
    cfg = load_run_config(Path("configs/m25_dev_b5_refined.json"))
    assert cfg.max_turns == 40
    assert cfg.orchestrator_max_steps == 200

    model_infos = {
        cfg.agent_llm: ModelInfo(
            slug=cfg.agent_llm,
            openrouter_id="qwen/qwen3.7-flash",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.05"),
            completion_price_per_1m=Decimal("0.20"),
        ),
        cfg.user_llm: ModelInfo(
            slug=cfg.user_llm,
            openrouter_id="openai/gpt-4.1-mini",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.40"),
            completion_price_per_1m=Decimal("1.60"),
        ),
    }

    captured: dict[str, Any] = {}

    class _FakeOrchestrator:
        def __init__(self, **kwargs: Any) -> None:
            captured["orchestrator_kwargs"] = kwargs
            self.agent = kwargs["agent"]
            self.agent_state = None

    def _fake_run_simulation(orchestrator: Any, **kwargs: Any) -> Any:
        captured["sim_kwargs"] = kwargs
        return SimpleNamespace(
            termination_reason="TerminationReason.USER_STOP",
            reward_info=SimpleNamespace(
                reward=1.0,
                reward_breakdown={"DB": 1.0},
                model_dump=lambda: {"reward": 1.0, "reward_breakdown": {"DB": 1.0}},
            ),
            messages=[],
        )

    class _FakeEnv:
        def get_tools(self) -> list[Any]:
            return []

        def get_policy(self) -> str:
            return "Policy"

        def get_user_tools(self, include: Any = None) -> list[Any]:
            return []

    fake_task = SimpleNamespace(
        id="task_034",
        evaluation_criteria=None,
        user_tools=None,
        user_scenario="Customer scenario",
    )
    monkeypatch.setattr("tau2.domains.banking_knowledge.environment.get_tasks", lambda: [fake_task])
    monkeypatch.setattr(
        "tau2.domains.banking_knowledge.environment.get_environment",
        lambda **kwargs: _FakeEnv(),
    )
    monkeypatch.setattr("tau2.orchestrator.orchestrator.Orchestrator", _FakeOrchestrator)
    monkeypatch.setattr("tau2.runner.simulation.run_simulation", _fake_run_simulation)

    executor = _build_tau2_task_executor(
        run_config=cfg,
        task_ids=["task_034"],
        model_infos=model_infos,
        resolved_user_llm_args={"temperature": 0.0},
    )
    guard = BudgetGuard(
        max_run_cost_usd=Decimal("2.00"),
        project_cost_ceiling_usd=Decimal("20.00"),
    )
    result = executor("task_034", guard)
    assert result.record.passed is True
    assert captured["orchestrator_kwargs"]["max_steps"] == 200
    assert captured["orchestrator_kwargs"]["validate_communication"] is False
    assert captured["orchestrator_kwargs"]["agent"].baseline_agent.max_turns == 40
    assert captured["sim_kwargs"]["env_kwargs"]["task"] is None

    # Verify manifest records orchestrator_max_steps independently from max_turns
    from dataclasses import replace

    custom_cfg = replace(cfg, max_turns=10, orchestrator_max_steps=175)
    custom_executor = _build_tau2_task_executor(
        run_config=custom_cfg,
        task_ids=["task_034"],
        model_infos=model_infos,
        resolved_user_llm_args={"temperature": 0.0},
    )
    custom_executor("task_034", guard)
    assert captured["orchestrator_kwargs"]["max_steps"] == 175
    assert captured["orchestrator_kwargs"]["agent"].baseline_agent.max_turns == 10


def test_runner_wires_haiku_nullable_temperature_and_logs_100k_context_warning(
    tmp_path: Path,
) -> None:
    cfg = load_run_config(Path("configs/m26_dev_h1_haiku_b5plus.json"))
    model_infos = {
        cfg.agent_llm: ModelInfo(
            slug=cfg.agent_llm,
            openrouter_id="anthropic/claude-haiku-5.5",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.10"),
            completion_price_per_1m=Decimal("0.50"),
        ),
        cfg.user_llm: ModelInfo(
            slug=cfg.user_llm,
            openrouter_id="openai/gpt-4.1-mini",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.40"),
            completion_price_per_1m=Decimal("1.60"),
        ),
    }

    def _exec_long_context(task_id: str, guard: BudgetGuard) -> TaskExecutionResult:
        guard.record_usage("agent", 105_000, 100, Decimal("0.050000"))
        trace = _make_trace(
            task_id,
            passed=True,
            latency_ms=250.0,
            tool_calls=[],
            messages=[],
            agent_prompt=105_000,
            agent_completion=100,
            user_prompt=0,
            user_completion=0,
            agent_cost="0.050000",
            user_cost="0",
        )
        trace["max_turn_prompt_tokens"] = 105_000
        trace["long_context_turns_over_100k"] = 1
        return TaskExecutionResult(
            record=TaskTraceRecord(
                task_id=task_id,
                passed=True,
                reward=1.0,
                reward_breakdown={"DB": 1.0},
                termination_reason="user_stop",
                agent_turns=1,
                stopped_reason=None,
                tool_calls=[],
                latency_ms=250.0,
                agent_prompt_tokens=105_000,
                agent_completion_tokens=100,
                user_prompt_tokens=0,
                user_completion_tokens=0,
                total_tokens=105_100,
                estimated_cost_usd=0.05,
                max_turn_prompt_tokens=105_000,
                long_context_turns_over_100k=1,
            ),
            trace_payload=trace,
        )

    _, manifest = _run_eval_batch(
        repo_root=Path("."),
        run_config=cfg,
        task_ids=["task_034"],
        model_infos=model_infos,
        output_dir=tmp_path,
        run_id="haiku_warning_test",
        task_executor=_exec_long_context,
    )
    assert manifest.agent_temperature is None
    assert manifest.agent_llm_args == {"reasoning_effort": "low"}
    assert len(manifest.warnings) == 1
    assert "task_034" in manifest.warnings[0]
    assert "100,000" in manifest.warnings[0]


def test_diagnostics_extracts_dense_and_grep_doc_recall_and_runner_task_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from eval_harness.config import bootstrap_runtime_env
    from eval_harness.runner import _build_tau2_task_executor

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "task_042.json").write_text(
        json.dumps({"id": "task_042", "required_documents": ["doc_dense_1", "doc_grep_2"]}),
        encoding="utf-8",
    )

    dense_only_trace = _make_trace(
        "task_042",
        passed=False,
        latency_ms=600.0,
        tool_calls=[
            {"id": "d1", "name": "KB_search", "arguments": {"query": "overdraft"}, "turn": 1},
        ],
        messages=[
            {
                "role": "tool",
                "id": "d1",
                "content": (
                    "1. Overdraft Rules\n"
                    "   ID: doc_dense_1\n"
                    "   Score: 0.8742\n"
                    "   Content: Policy details...\n\n"
                    "[Timing: retrieval=120ms, total=145ms]"
                ),
            }
        ],
    )
    assert extract_kb_retrieved_doc_ids(dense_only_trace) == {"doc_dense_1"}
    dense_diag = analyze_task_trace(
        dense_only_trace,
        required_documents=["doc_dense_1", "doc_grep_2"],
    )
    assert dense_diag.doc_recall == pytest.approx(0.5)
    assert dense_diag.missing_required_docs == ("doc_grep_2",)

    dense_grep_trace = _make_trace(
        "task_042",
        passed=True,
        latency_ms=700.0,
        tool_calls=[
            {"id": "d1", "name": "KB_search", "arguments": {"query": "overdraft"}, "turn": 1},
            {"id": "g1", "name": "grep", "arguments": {"pattern": "9K2X"}, "turn": 2},
        ],
        messages=[
            {
                "role": "tool",
                "id": "d1",
                "content": (
                    "1. Overdraft Rules\n"
                    "   ID: doc_dense_1\n"
                    "   Score: 0.8742\n"
                    "   Content: Policy details...\n\n"
                    "[Timing: retrieval=120ms, total=145ms]"
                ),
            },
            {
                "role": "tool",
                "id": "g1",
                "content": (
                    "1. Special Support Codes\n"
                    "   ID: doc_grep_2\n"
                    "   Score: 2.0000\n"
                    "   Content: Bypass code 9K2X..."
                ),
            },
        ],
    )
    assert extract_kb_retrieved_doc_ids(dense_grep_trace) == {"doc_dense_1", "doc_grep_2"}

    run_dir = tmp_path / "dense_grep_run"
    write_task_trace(run_dir, "task_042", dense_grep_trace)
    write_manifest(
        run_dir,
        RunManifest(
            schema_version="1.0",
            run_id="dense_grep_run",
            created_at_utc="2026-12-02T00:00:00Z",
            git_commit="abc",
            tau2_version="1.0.1",
            tau2_commit="def",
            domain="banking_knowledge",
            retrieval_config="qwen_embeddings_grep",
            split="dev",
            seed=42,
            num_trials=1,
            agent_llm="openrouter/anthropic/claude-haiku-5.5",
            user_llm="openrouter/openai/gpt-4.1-mini",
            max_turns=40,
            max_run_cost_usd=2.0,
            project_cost_ceiling_usd=20.0,
            task_ids=["task_042"],
            tasks_completed=1,
            tasks_passed=1,
            total_tokens=1580,
            total_estimated_cost_usd=0.0015,
            budget_exceeded=False,
            results=[],
            role="candidate_eval",
            tasks_scheduled=1,
        ),
    )
    summary = analyze_run_dir(run_dir, tasks_dir=tasks_dir)
    assert summary.retrieval_config == "qwen_embeddings_grep"
    assert summary.mean_doc_recall == pytest.approx(1.0)
    assert summary.micro_doc_recall == pytest.approx(1.0)
    assert summary.per_task[0].signals.kb_search_calls == 1
    assert summary.per_task[0].signals.grep_calls == 1

    bootstrap_runtime_env(Path("."))
    oracle_cfg = load_run_config(Path("configs/m28_dev_h1_oracle_golden.json"))
    raw_h2 = json.loads(Path("configs/m28_dev_h1_oracle_golden.json").read_text(encoding="utf-8"))
    raw_h2["retrieval_config"] = "qwen_embeddings"
    raw_h2["role"] = "candidate_eval"
    h2_path = tmp_path / "h2.json"
    h2_path.write_text(json.dumps(raw_h2), encoding="utf-8")
    h2_cfg = load_run_config(h2_path)

    env_calls: list[dict[str, Any]] = []

    class _FakeEnv:
        def get_tools(self) -> list[Any]:
            return []

        def get_policy(self) -> str:
            return "Policy"

        def get_user_tools(self, include: Any = None) -> list[Any]:
            return []

    def _fake_get_environment(**kwargs: Any) -> _FakeEnv:
        env_calls.append(kwargs)
        return _FakeEnv()

    class _FakeOrchestrator:
        def __init__(self, **kwargs: Any) -> None:
            self.agent_state = None

    def _fake_run_simulation(orchestrator: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            termination_reason="TerminationReason.USER_STOP",
            reward_info=SimpleNamespace(
                reward=1.0,
                reward_breakdown={"DB": 1.0},
                model_dump=lambda: {"reward": 1.0, "reward_breakdown": {"DB": 1.0}},
            ),
            messages=[],
        )

    fake_task = SimpleNamespace(
        id="task_034",
        evaluation_criteria=None,
        user_tools=None,
        user_scenario="Customer scenario",
    )
    monkeypatch.setattr("tau2.domains.banking_knowledge.environment.get_tasks", lambda: [fake_task])
    monkeypatch.setattr(
        "tau2.domains.banking_knowledge.environment.get_environment", _fake_get_environment
    )
    monkeypatch.setattr("tau2.orchestrator.orchestrator.Orchestrator", _FakeOrchestrator)
    monkeypatch.setattr("tau2.runner.simulation.run_simulation", _fake_run_simulation)

    model_infos = {
        oracle_cfg.agent_llm: ModelInfo(
            slug=oracle_cfg.agent_llm,
            openrouter_id="anthropic/claude-haiku-5.5",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.10"),
            completion_price_per_1m=Decimal("0.50"),
        ),
        oracle_cfg.user_llm: ModelInfo(
            slug=oracle_cfg.user_llm,
            openrouter_id="openai/gpt-4.1-mini",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.40"),
            completion_price_per_1m=Decimal("1.60"),
        ),
    }
    guard = BudgetGuard(max_run_cost_usd=Decimal("2.00"), project_cost_ceiling_usd=Decimal("20.00"))
    _build_tau2_task_executor(
        run_config=h2_cfg,
        task_ids=["task_034"],
        model_infos=model_infos,
        resolved_user_llm_args={"temperature": 0.0},
    )("task_034", guard)
    _build_tau2_task_executor(
        run_config=oracle_cfg,
        task_ids=["task_034"],
        model_infos=model_infos,
        resolved_user_llm_args={"temperature": 0.0},
    )("task_034", guard)

    assert len(env_calls) == 2
    assert env_calls[0]["retrieval_variant"] == "qwen_embeddings"
    assert env_calls[0]["task"] is None
    assert env_calls[1]["retrieval_variant"] == "golden_retrieval"
    assert env_calls[1]["task"] is not None


def test_ensure_qwen_embeddings_cache_batches_writes_and_hits_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tau2.knowledge.embeddings_cache import EmbeddingsCache

    from eval_harness.runner import ensure_qwen_embeddings_cache

    fake_docs = [
        {"id": f"doc_{i}", "text": f"Document body {i}", "title": f"Title {i}"} for i in range(5)
    ]
    fake_cache = EmbeddingsCache(cache_dir=str(tmp_path / ".embeddings_cache"))
    embed_calls: list[list[str]] = []
    init_kwargs: list[dict[str, Any]] = []

    class _FakeEmbeddingsClient:
        def create(self, *, input: list[str], model: str, encoding_format: str) -> Any:
            embed_calls.append(list(input))
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[float(len(t)), 1.0]) for t in input],
                usage=SimpleNamespace(
                    prompt_tokens=len(input) * 10,
                    model_dump=lambda: {"prompt_tokens": len(input) * 10, "cost": 0.0001},
                ),
            )

    class _FakeOpenRouterEmbedder:
        def __init__(self, **kwargs: Any) -> None:
            init_kwargs.append(kwargs)
            self.model_api_string = "qwen/qwen3-embedding-8b"
            self.encoding_format = "float"
            self.client = SimpleNamespace(embeddings=_FakeEmbeddingsClient())

    monkeypatch.setattr(
        "tau2.domains.banking_knowledge.environment.get_knowledge_base",
        lambda: object(),
    )
    monkeypatch.setattr(
        "tau2.domains.banking_knowledge.retrieval.get_or_create_docs",
        lambda kb: fake_docs,
    )
    monkeypatch.setattr("tau2.knowledge.embeddings_cache.get_embeddings_cache", lambda: fake_cache)
    monkeypatch.setattr("tau2.knowledge.embedders.OpenRouterEmbedder", _FakeOpenRouterEmbedder)

    first = ensure_qwen_embeddings_cache(batch_size=2, inter_batch_delay_s=0.0)
    assert first.cache_hit is False
    assert first.num_documents == 5
    assert first.batches == 3
    assert first.prompt_tokens == 50
    assert first.cost_usd == Decimal("0.0003")
    assert init_kwargs == [{"model": "qwen3-embedding-8b", "query_instruction": ""}]
    assert [len(b) for b in embed_calls] == [2, 2, 1]

    second = ensure_qwen_embeddings_cache(batch_size=2, inter_batch_delay_s=0.0)
    assert second.cache_hit is True
    assert second.num_documents == 5
    assert len(embed_calls) == 3


def test_runner_cli_enforces_held_out_firewall_and_unlocks_with_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from eval_harness import runner

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_harness.runner",
            "--config",
            "configs/m3_held_out_h0_baseline.json",
            "--check-models-only",
        ],
    )
    with pytest.raises(HeldOutFirewallError):
        runner.main()

    def _fake_check_models(slugs: list[str]) -> dict[str, ModelInfo]:
        return {
            slug: ModelInfo(
                slug=slug,
                openrouter_id=slug.removeprefix("openrouter/"),
                available=True,
                supports_tools=True,
                prompt_price_per_1m=Decimal("0.10"),
                completion_price_per_1m=Decimal("0.50"),
            )
            for slug in slugs
        }

    monkeypatch.setattr(runner, "check_openrouter_models", _fake_check_models)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_harness.runner",
            "--config",
            "configs/m3_held_out_h0_baseline.json",
            "--confirm-frozen-held-out-eval",
            "--check-models-only",
        ],
    )
    assert runner.main() == 0


def test_multi_trial_runner_deterministic_seeds_and_trial_level_resumability(
    tmp_path: Path,
) -> None:
    cfg = load_run_config(
        Path("configs/m3_held_out_h2_dense_guarded.json"),
        confirm_frozen_held_out_eval=True,
    )
    model_infos = {
        cfg.agent_llm: ModelInfo(
            slug=cfg.agent_llm,
            openrouter_id="anthropic/claude-haiku-5.5",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.10"),
            completion_price_per_1m=Decimal("0.50"),
        ),
        cfg.user_llm: ModelInfo(
            slug=cfg.user_llm,
            openrouter_id="openai/gpt-4.1-mini",
            available=True,
            supports_tools=True,
            prompt_price_per_1m=Decimal("0.40"),
            completion_price_per_1m=Decimal("1.60"),
        ),
    }

    calls_1: list[tuple[str, int, int | None]] = []

    def _exec_pass_1(
        task_id: str,
        guard: BudgetGuard,
        *,
        trial_idx: int = 0,
        trial_seed: int | None = None,
    ) -> TaskExecutionResult:
        calls_1.append((task_id, trial_idx, trial_seed))
        if (task_id, trial_idx) == ("task_010", 2):
            trace_err = _make_trace(
                task_id,
                passed=False,
                latency_ms=25.0,
                tool_calls=[],
                messages=[],
                error="RateLimitError: 429",
                agent_prompt=0,
                agent_completion=0,
                user_prompt=0,
                user_completion=0,
                agent_cost="0",
                user_cost="0",
            )
            return TaskExecutionResult(
                record=TaskTraceRecord(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    reward_breakdown={},
                    termination_reason="error",
                    agent_turns=0,
                    stopped_reason=None,
                    tool_calls=[],
                    latency_ms=25.0,
                    agent_prompt_tokens=0,
                    agent_completion_tokens=0,
                    user_prompt_tokens=0,
                    user_completion_tokens=0,
                    total_tokens=0,
                    estimated_cost_usd=0.0,
                    error="RateLimitError: 429",
                    trial_idx=trial_idx,
                    trial_seed=trial_seed,
                ),
                trace_payload=trace_err,
            )

        guard.record_usage("agent", 100, 20, Decimal("0.001000"))
        guard.record_usage("user", 50, 10, Decimal("0.000500"))
        passed = trial_idx % 2 == 0
        trace = _make_trace(
            task_id,
            passed=passed,
            latency_ms=100.0 + trial_idx * 10.0,
            tool_calls=[],
            messages=[],
            agent_prompt=100,
            agent_completion=20,
            user_prompt=50,
            user_completion=10,
            agent_cost="0.001000",
            user_cost="0.000500",
        )
        return TaskExecutionResult(
            record=TaskTraceRecord(
                task_id=task_id,
                passed=passed,
                reward=1.0 if passed else 0.0,
                reward_breakdown={"DB": 1.0 if passed else 0.0},
                termination_reason="TerminationReason.USER_STOP",
                agent_turns=3,
                stopped_reason=None,
                tool_calls=[],
                latency_ms=100.0 + trial_idx * 10.0,
                agent_prompt_tokens=100,
                agent_completion_tokens=20,
                user_prompt_tokens=50,
                user_completion_tokens=10,
                total_tokens=180,
                estimated_cost_usd=0.0015,
                actual_billed_cost_usd=0.0015,
                uncached_estimated_cost_usd=0.0020,
                trial_idx=trial_idx,
                trial_seed=trial_seed,
            ),
            trace_payload=trace,
        )

    run_dir, m1 = _run_eval_batch(
        repo_root=Path("."),
        run_config=cfg,
        task_ids=["task_007", "task_010"],
        model_infos=model_infos,
        output_dir=tmp_path,
        run_id="m3_multi_trial_resume",
        task_executor=_exec_pass_1,
    )
    assert len(calls_1) == 8
    assert sorted({seed for _, _, seed in calls_1}) == [42, 43, 44, 45]
    assert m1.tasks_scheduled == 8
    assert m1.tasks_completed == 8
    assert m1.agent_core_git_sha not in ("", "unknown")
    assert not m1.agent_core_git_sha.endswith("-dirty")
    assert (run_dir / "traces" / "task_007__trial_0.json").is_file()
    assert (run_dir / "traces" / "task_010__trial_2.json").is_file()

    # Simulate an interrupted trial by deleting task_007__trial_3.json before resuming.
    (run_dir / "traces" / "task_007__trial_3.json").unlink()

    calls_2: list[tuple[str, int, int | None]] = []

    def _exec_pass_2(
        task_id: str,
        guard: BudgetGuard,
        *,
        trial_idx: int = 0,
        trial_seed: int | None = None,
    ) -> TaskExecutionResult:
        calls_2.append((task_id, trial_idx, trial_seed))
        guard.record_usage("agent", 100, 20, Decimal("0.001000"))
        guard.record_usage("user", 50, 10, Decimal("0.000500"))
        trace = _make_trace(
            task_id,
            passed=True,
            latency_ms=120.0,
            tool_calls=[],
            messages=[],
            agent_prompt=100,
            agent_completion=20,
            user_prompt=50,
            user_completion=10,
            agent_cost="0.001000",
            user_cost="0.000500",
        )
        return TaskExecutionResult(
            record=TaskTraceRecord(
                task_id=task_id,
                passed=True,
                reward=1.0,
                reward_breakdown={"DB": 1.0},
                termination_reason="TerminationReason.USER_STOP",
                agent_turns=3,
                stopped_reason=None,
                tool_calls=[],
                latency_ms=120.0,
                agent_prompt_tokens=100,
                agent_completion_tokens=20,
                user_prompt_tokens=50,
                user_completion_tokens=10,
                total_tokens=180,
                estimated_cost_usd=0.0015,
                actual_billed_cost_usd=0.0015,
                uncached_estimated_cost_usd=0.0020,
                trial_idx=trial_idx,
                trial_seed=trial_seed,
            ),
            trace_payload=trace,
        )

    resumed_dir, m2 = _run_eval_batch(
        repo_root=Path("."),
        run_config=cfg,
        task_ids=["task_007", "task_010"],
        model_infos=model_infos,
        output_dir=tmp_path,
        resume_dir=run_dir,
        task_executor=_exec_pass_2,
    )
    assert resumed_dir == run_dir
    assert calls_2 == [("task_010", 2, 44), ("task_007", 3, 45)]
    assert m2.tasks_scheduled == 8
    assert m2.tasks_completed == 8
    assert m2.total_estimated_cost_usd == pytest.approx(8 * 0.0015)


def test_diagnostics_multi_trial_pass_hat_k_wilson_action_completion_and_economics(
    tmp_path: Path,
) -> None:
    assert compute_pass_hat_k(4, 0, 1) == 0.0
    assert compute_pass_hat_k(4, 2, 1) == pytest.approx(0.5)
    assert compute_pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)
    assert compute_pass_hat_k(4, 3, 3) == pytest.approx(0.25)
    assert compute_pass_hat_k(4, 4, 4) == 1.0

    assert compute_wilson_ci_95(0, 30) == (0.0, 11.35)
    assert compute_wilson_ci_95(60, 120) == (41.19, 58.81)

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task_specs = {
        "task_007": ("DB", ["d1", "d2"], 2),
        "task_010": ("ACTION", ["d3"], 4),
        "task_015": ("DB", ["d4"], 2),
    }
    for tid, (basis, docs, act_count) in task_specs.items():
        (tasks_dir / f"{tid}.json").write_text(
            json.dumps(
                {
                    "id": tid,
                    "required_documents": docs,
                    "evaluation_criteria": {
                        "reward_basis": [basis],
                        "actions": [{"name": f"a_{i}"} for i in range(act_count)],
                    },
                }
            ),
            encoding="utf-8",
        )

    def _write_multi_trial_run(
        name: str,
        outcomes_by_task: dict[str, list[bool]],
        *,
        action_matches_by_task: dict[str, list[tuple[int, int]]],
        guard_triggers_first_trial: list[dict[str, Any]] | None = None,
    ) -> Path:
        run_dir = tmp_path / name
        task_ids = list(outcomes_by_task.keys())
        num_trials = 4
        write_manifest(
            run_dir,
            RunManifest(
                schema_version="1.0",
                run_id=name,
                created_at_utc="2026-12-02T00:00:00Z",
                git_commit="abc",
                tau2_version="1.0.1",
                tau2_commit="def",
                domain="banking_knowledge",
                retrieval_config="qwen_embeddings",
                split="held_out",
                seed=42,
                num_trials=num_trials,
                agent_llm="openrouter/anthropic/claude-haiku-5.5",
                user_llm="openrouter/openai/gpt-4.1-mini",
                max_turns=40,
                max_run_cost_usd=5.0,
                project_cost_ceiling_usd=20.0,
                task_ids=task_ids,
                tasks_completed=len(task_ids) * num_trials,
                tasks_passed=sum(1 for vals in outcomes_by_task.values() for v in vals if v),
                total_tokens=12000,
                total_estimated_cost_usd=0.06,
                budget_exceeded=False,
                results=[],
                tasks_scheduled=len(task_ids) * num_trials,
                agent_core_git_sha="deadbeef",
            ),
        )
        for tid in task_ids:
            basis, docs, _ = task_specs[tid]
            for trial_idx in range(num_trials):
                ok = outcomes_by_task[tid][trial_idx]
                matched, total = action_matches_by_task[tid][trial_idx]
                trace = _make_trace(
                    tid,
                    passed=ok,
                    latency_ms=1000.0 + trial_idx * 500.0,
                    tool_calls=[
                        {
                            "id": f"k_{tid}_{trial_idx}",
                            "name": "KB_search",
                            "arguments": {"query": "x"},
                        }
                    ],
                    messages=[
                        {
                            "id": f"k_{tid}_{trial_idx}",
                            "role": "tool",
                            "content": f"1. Doc\n   ID: {docs[0]}\n   Score: 1.0\n   Content: ok",
                        }
                    ],
                    reward_basis=basis,
                    agent_cost="0.004000",
                    user_cost="0.001000",
                )
                trace["trial_idx"] = trial_idx
                trace["trial_seed"] = 42 + trial_idx
                trace["actual_billed_cost_usd"] = 0.005
                trace["uncached_estimated_cost_usd"] = 0.010
                trace["max_turn_prompt_tokens"] = (
                    110_000 if (tid == "task_015" and trial_idx == 0) else 5000
                )
                trace["long_context_turns_over_100k"] = (
                    2 if (tid == "task_015" and trial_idx == 0) else 0
                )
                trace["reward_info"] = {
                    "reward": 1.0 if ok else 0.0,
                    "reward_basis": [basis],
                    "action_checks": [{"action_match": idx < matched} for idx in range(total)],
                }
                if guard_triggers_first_trial and tid == "task_007" and trial_idx == 0:
                    trace["guard_triggers"] = guard_triggers_first_trial
                write_task_trace(run_dir, tid, trace, trial_idx=trial_idx)
        return run_dir

    # H0: task_007 passes 2/4, task_010 passes 0/4, task_015 passes 0/4 -> 2/12 passed
    h0_dir = _write_multi_trial_run(
        "h0_run",
        {
            "task_007": [True, False, True, False],
            "task_010": [False, False, False, False],
            "task_015": [False, False, False, False],
        },
        action_matches_by_task={
            "task_007": [(2, 2), (1, 2), (2, 2), (1, 2)],
            "task_010": [(2, 4), (1, 4), (0, 4), (1, 4)],
            "task_015": [(0, 2), (0, 2), (1, 2), (0, 2)],
        },
    )
    # H2: task_007 passes 4/4, task_010 passes 2/4, task_015 passes 0/4 -> 6/12 passed
    h2_dir = _write_multi_trial_run(
        "h2_run",
        {
            "task_007": [True, True, True, True],
            "task_010": [True, False, True, False],
            "task_015": [False, False, False, False],
        },
        action_matches_by_task={
            "task_007": [(2, 2), (2, 2), (2, 2), (2, 2)],
            "task_010": [(4, 4), (2, 4), (4, 4), (2, 4)],
            "task_015": [(1, 2), (1, 2), (1, 2), (0, 2)],
        },
        guard_triggers_first_trial=[
            {
                "turn": 2,
                "guard_type": "direct_unknown_tool",
                "tool_name": "foo_1234",
                "detail": "foo_1234",
                "recovered": True,
            },
            {
                "turn": 4,
                "guard_type": "ungrounded_timestamp",
                "tool_name": "log_verification",
                "detail": "time_verified=PLACEHOLDER",
                "recovered": False,
            },
        ],
    )

    with pytest.raises(HeldOutFirewallError):
        analyze_run_dir(h2_dir, tasks_dir=tasks_dir)

    h0_summary = analyze_run_dir(
        h0_dir,
        tasks_dir=tasks_dir,
        confirm_frozen_held_out_eval=True,
    )
    h2_summary = analyze_run_dir(
        h2_dir,
        tasks_dir=tasks_dir,
        confirm_frozen_held_out_eval=True,
    )

    # H2 pass^k: task_007 (4/4 -> 1,1,1,1), task_010 (2/4 -> 0.5, 1/6, 0, 0), task_015 (0/4 -> 0)
    assert h2_summary.pass_hat_1_raw == "6/12"
    assert h2_summary.pass_hat_4_raw == "1/3"
    assert h2_summary.at_least_1_passed_raw == "2/3"
    assert h2_summary.at_least_1_passed_pct == pytest.approx(66.67)
    assert h2_summary.pass_hat_k_pct[1] == pytest.approx(50.0)
    assert h2_summary.pass_hat_k_pct[2] == pytest.approx(round(((1.0 + 1 / 6) / 3.0) * 100.0, 2))
    assert h2_summary.pass_hat_k_pct[3] == pytest.approx(round((1.0 / 3.0) * 100.0, 2))
    assert h2_summary.pass_hat_k_pct[4] == pytest.approx(33.33)
    assert h2_summary.pass_hat_1_wilson_95_pct == compute_wilson_ci_95(6, 12)
    assert h2_summary.pass_hat_4_wilson_95_pct == compute_wilson_ci_95(1, 3)

    assert h2_summary.reward_basis_breakdown["DB"].simulations_total == 8
    assert h2_summary.reward_basis_breakdown["DB"].simulations_passed == 4
    assert h2_summary.reward_basis_breakdown["ACTION"].simulations_total == 4
    assert h2_summary.reward_basis_breakdown["ACTION"].simulations_passed == 2

    # Action completion rates for H2: [1,1,1,1, 1,0.5,1,0.5, 0.5,0.5,0.5,0] ->
    # sorted: [0, 0.5*5, 1.0*6], mean=8.5/12=0.7083, median=(0.5+1.0)/2=0.75
    assert h2_summary.mean_action_completion_rate == pytest.approx(0.7083)
    assert h2_summary.median_action_completion_rate == pytest.approx(0.75)
    assert "NOT a pass score" in h2_summary.action_completion_note

    # Guardrail metrics, long-context, and economics
    assert h2_summary.guard_triggers_total == 2
    assert h2_summary.guard_triggers_recovered == 1
    assert h2_summary.guard_recovery_rate_pct == pytest.approx(50.0)
    assert len(h2_summary.guard_unrecovered_details) == 1
    assert h2_summary.simulations_over_100k_context == 1
    assert h2_summary.long_context_turns_over_100k == 2
    assert h2_summary.total_actual_billed_cost_usd == Decimal("0.060")
    assert h2_summary.mean_billed_cost_per_simulation_usd == Decimal("0.005")
    assert h2_summary.cost_per_successful_simulation_usd == Decimal("0.010")
    assert h2_summary.agent_core_git_sha == "deadbeef"

    serialized = summary_to_dict(h2_summary)
    assert serialized["cost_per_successful_simulation_usd"] == "0.010000"
    assert serialized["mean_billed_cost_per_simulation_usd"] == "0.005000"

    comparison = compare_multi_trial_runs(h0_summary, h2_summary)
    assert comparison.candidate_more_passes == ("task_007", "task_010")
    assert comparison.tied_zero_passes == ("task_015",)
    assert comparison.candidate_fewer_passes == ()
    assert comparison.tied_passing == ()
