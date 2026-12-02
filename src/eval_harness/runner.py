"""CLI runner executing bounded, resumable, budget-guarded tau2-bench evaluations."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import inspect
import json
import os
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import litellm

from agent_core.baseline_agent import BaselineBankingAgent
from agent_core.litellm_client import (
    LiteLLMClient,
    compute_token_cost_usd,
    extract_cached_tokens,
    extract_openrouter_billed_cost,
)
from eval_harness.budget import BudgetExceededError, BudgetGuard
from eval_harness.config import (
    ModelPricing,
    RunConfig,
    bootstrap_runtime_env,
    build_agent_llm_args,
    build_user_llm_args,
    load_run_config,
)
from eval_harness.manifest import (
    GuardTriggerRecord,
    RunManifest,
    TaskTraceRecord,
    ToolCallRecord,
    build_decimal_cost_float,
    compute_cache_hit_rate_pct,
    load_completed_trial_traces,
    write_manifest,
    write_task_trace,
)
from eval_harness.openrouter import ModelInfo, check_openrouter_models
from eval_harness.splits import (
    PROTECTED_SPLIT,
    HeldOutFirewallError,
    TaskSplitManifest,
    load_task_splits,
    select_task_ids,
)


@dataclass(frozen=True)
class TaskExecutionResult:
    """Normalized per-task outcome returned by a task executor."""

    record: TaskTraceRecord
    trace_payload: dict[str, Any]
    aborted_for_budget: bool = False


TaskExecutor = Callable[..., TaskExecutionResult]


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _get_git_commit(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _is_agent_core_clean(repo_root: Path) -> bool:
    if not (repo_root / ".git").exists():
        return True
    res = subprocess.run(
        ["git", "status", "--porcelain", "--", "src/agent_core"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.returncode == 0 and not res.stdout.strip()


def _get_agent_core_git_sha(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD:src/agent_core"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return "unknown"
    sha = res.stdout.strip()
    return sha if _is_agent_core_clean(repo_root) else f"{sha}-dirty"


def _get_agent_core_last_commit(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "log", "-n", "1", "--format=%H", "--", "src/agent_core"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "unknown"


def _get_tau2_commit(repo_root: Path) -> str:
    vendor_repo = repo_root / "vendor" / "tau2-bench"
    if vendor_repo.is_dir():
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=vendor_repo,
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    return "unknown"


def _get_tau2_version() -> str:
    try:
        return importlib.metadata.version("tau2")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _resolve_pricing(
    slug: str,
    model_info: ModelInfo,
    fallbacks: dict[str, ModelPricing],
) -> tuple[Decimal | None, Decimal | None]:
    prompt_rate = model_info.prompt_price_per_1m
    completion_rate = model_info.completion_price_per_1m
    if (prompt_rate is None or completion_rate is None) and slug in fallbacks:
        fb = fallbacks[slug]
        if prompt_rate is None:
            prompt_rate = fb.prompt_usd
        if completion_rate is None:
            completion_rate = fb.completion_usd
    return prompt_rate, completion_rate


@dataclass(frozen=True)
class ParticipantUsageSummary:
    """Aggregated token, cache, and cost metrics for one simulation participant."""

    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    actual_billed_cost_usd: Decimal
    uncached_estimated_cost_usd: Decimal


def _extract_user_usage_and_cost(
    messages: list[Any],
    user_prompt_rate: Decimal | None,
    user_completion_rate: Decimal | None,
) -> ParticipantUsageSummary:
    from tau2.data_model.message import UserMessage

    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    actual_billed_cost = Decimal("0")
    uncached_estimated_cost = Decimal("0")

    for msg in messages:
        if not isinstance(msg, UserMessage):
            continue
        usage = msg.usage or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        prompt_tokens += p_tok
        completion_tokens += c_tok

        raw_data = getattr(msg, "raw_data", None)
        raw_usage = raw_data.get("usage") if isinstance(raw_data, Mapping) else None
        cached_tokens += extract_cached_tokens(raw_usage if raw_usage is not None else usage)

        turn_uncached = compute_token_cost_usd(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            prompt_price_per_1m=user_prompt_rate,
            completion_price_per_1m=user_completion_rate,
        )
        uncached_estimated_cost += turn_uncached

        raw_billed = extract_openrouter_billed_cost(raw_data, raw_usage)
        if raw_billed is not None:
            actual_billed_cost += raw_billed
        elif msg.cost is not None and msg.cost > 0:
            actual_billed_cost += Decimal(str(msg.cost))
        elif p_tok > 0 or c_tok > 0:
            actual_billed_cost += turn_uncached

    return ParticipantUsageSummary(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        actual_billed_cost_usd=actual_billed_cost,
        uncached_estimated_cost_usd=uncached_estimated_cost,
    )


def _serialize_message(msg: Any) -> dict[str, Any]:
    if hasattr(msg, "model_dump"):
        data = msg.model_dump(exclude={"raw_data", "audio_content"})
        return dict(data)
    return {"repr": str(msg)}


def select_execution_task_ids(
    split_task_ids: Sequence[str],
    requested_task_ids: Sequence[str] | None = None,
    *,
    split_manifest: TaskSplitManifest | None = None,
    allow_held_out: bool = False,
) -> list[str]:
    """Filter executable split task IDs while enforcing the held-out firewall."""
    if not requested_task_ids:
        return list(split_task_ids)

    protected_ids = set()
    if split_manifest is not None and not allow_held_out:
        protected_ids = set(split_manifest.splits.get(PROTECTED_SPLIT, ()))

    allowed_ids = set(split_task_ids)
    selected: list[str] = []
    seen: set[str] = set()
    for raw_id in requested_task_ids:
        task_id = raw_id.strip()
        if not task_id:
            continue
        if task_id in protected_ids:
            raise HeldOutFirewallError(
                f"Task {task_id!r} belongs to '{PROTECTED_SPLIT}' and is blocked by the firewall."
            )
        if task_id not in allowed_ids:
            raise ValueError(f"Requested task_id {task_id!r} is not in the selected split.")
        if task_id not in seen:
            selected.append(task_id)
            seen.add(task_id)

    if not selected:
        raise ValueError("--task-ids did not contain any valid task IDs.")
    return selected


def _seed_budget_guard_from_records(
    budget_guard: BudgetGuard,
    completed_records: Mapping[Any, TaskTraceRecord],
    completed_traces: Mapping[Any, dict[str, Any]],
) -> None:
    """Replay prior completed trial usage into BudgetGuard when resuming a run."""
    for key, record in completed_records.items():
        trace = completed_traces.get(key) or {}
        cost_breakdown = trace.get("cost_breakdown") or {}
        if "agent_usd" in cost_breakdown or "user_usd" in cost_breakdown:
            agent_cost = Decimal(str(cost_breakdown.get("agent_usd", "0")))
            user_cost = Decimal(str(cost_breakdown.get("user_usd", "0")))
        else:
            agent_cost = Decimal(str(record.estimated_cost_usd))
            user_cost = Decimal("0")

        budget_guard.agent_prompt_tokens += record.agent_prompt_tokens
        budget_guard.agent_completion_tokens += record.agent_completion_tokens
        budget_guard.agent_cost_usd += agent_cost
        budget_guard.user_prompt_tokens += record.user_prompt_tokens
        budget_guard.user_completion_tokens += record.user_completion_tokens
        budget_guard.user_cost_usd += user_cost

    if budget_guard.total_cost_usd >= budget_guard.effective_ceiling_usd:
        budget_guard.budget_exceeded = True


def _build_manifest(
    *,
    repo_root: Path,
    run_config: RunConfig,
    resolved_user_llm_args: dict[str, Any],
    run_id: str,
    created_at_utc: str,
    task_ids: list[str],
    records_by_trial: dict[tuple[str, int], TaskTraceRecord],
    budget_guard: BudgetGuard,
) -> RunManifest:
    ordered_results = [
        records_by_trial[(tid, tidx)]
        for tidx in range(run_config.num_trials)
        for tid in task_ids
        if (tid, tidx) in records_by_trial
    ]
    total_tokens = sum(r.total_tokens for r in ordered_results)
    total_prompt_tokens = sum(r.agent_prompt_tokens + r.user_prompt_tokens for r in ordered_results)
    total_cached_tokens = sum(r.total_cached_tokens for r in ordered_results)
    total_actual_billed = sum(
        (Decimal(str(r.actual_billed_cost_usd)) for r in ordered_results), Decimal("0")
    )
    total_uncached_estimated = sum(
        (Decimal(str(r.uncached_estimated_cost_usd)) for r in ordered_results), Decimal("0")
    )
    all_triggers = [gt for r in ordered_results for gt in r.guard_triggers]
    triggers_by_type = dict(sorted(Counter(gt.guard_type for gt in all_triggers).items()))
    warnings = [
        (
            f"Long-context pricing tier warning: "
            f"{f'{r.task_id} (trial {r.trial_idx})' if run_config.num_trials > 1 else r.task_id} "
            f"reached max_turn_prompt_tokens={r.max_turn_prompt_tokens} (>= 100,000) "
            f"across {r.long_context_turns_over_100k} turn(s)."
        )
        for r in ordered_results
        if r.max_turn_prompt_tokens >= 100_000 or r.long_context_turns_over_100k > 0
    ]
    return RunManifest(
        schema_version="1.0",
        run_id=run_id,
        created_at_utc=created_at_utc,
        git_commit=_get_git_commit(repo_root),
        tau2_version=_get_tau2_version(),
        tau2_commit=_get_tau2_commit(repo_root),
        domain=run_config.domain,
        retrieval_config=run_config.retrieval_config,
        split=run_config.split,
        seed=run_config.seed,
        num_trials=run_config.num_trials,
        agent_llm=run_config.agent_llm,
        user_llm=run_config.user_llm,
        max_turns=run_config.max_turns,
        max_run_cost_usd=build_decimal_cost_float(run_config.budget.max_run_cost_usd),
        project_cost_ceiling_usd=build_decimal_cost_float(
            run_config.budget.project_cost_ceiling_usd
        ),
        task_ids=task_ids,
        tasks_completed=len(ordered_results),
        tasks_passed=sum(1 for r in ordered_results if r.passed),
        total_tokens=total_tokens,
        total_estimated_cost_usd=build_decimal_cost_float(budget_guard.total_cost_usd),
        budget_exceeded=budget_guard.budget_exceeded,
        results=ordered_results,
        role=run_config.role,
        agent_temperature=run_config.agent_temperature,
        agent_llm_args=build_agent_llm_args(run_config),
        user_llm_args=dict(resolved_user_llm_args),
        tasks_scheduled=len(task_ids) * run_config.num_trials,
        agent_features=run_config.agent_features.to_dict(),
        total_prompt_tokens=total_prompt_tokens,
        total_cached_tokens=total_cached_tokens,
        cache_hit_rate_pct=compute_cache_hit_rate_pct(total_cached_tokens, total_prompt_tokens),
        total_actual_billed_cost_usd=build_decimal_cost_float(total_actual_billed),
        total_uncached_estimated_cost_usd=build_decimal_cost_float(total_uncached_estimated),
        guard_triggers_total=len(all_triggers),
        guard_triggers_recovered=sum(1 for gt in all_triggers if gt.recovered),
        guard_triggers_by_type=triggers_by_type,
        orchestrator_max_steps=run_config.orchestrator_max_steps,
        warnings=warnings,
        agent_core_git_sha=_get_agent_core_git_sha(repo_root),
        agent_core_last_commit=_get_agent_core_last_commit(repo_root),
    )


def _build_tau2_task_executor(
    *,
    run_config: RunConfig,
    task_ids: list[str],
    model_infos: dict[str, ModelInfo],
    resolved_user_llm_args: dict[str, Any],
) -> TaskExecutor:
    # Import tau2 only after bootstrap_runtime_env() has set TAU2_DATA_DIR.
    from tau2.domains.banking_knowledge.environment import get_environment, get_tasks
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.build import _derive_read_log_allowlist
    from tau2.runner.simulation import run_simulation
    from tau2.user.user_simulator import UserSimulator

    from eval_harness.tau2_adapter import Tau2BaselineAgentAdapter, tau2_tool_to_spec

    all_tasks = {task.id: task for task in get_tasks()}
    missing_ids = [tid for tid in task_ids if tid not in all_tasks]
    if missing_ids:
        raise KeyError(f"Split task IDs not found in tau2 banking_knowledge: {missing_ids}")

    agent_prompt_rate, agent_completion_rate = _resolve_pricing(
        run_config.agent_llm,
        model_infos[run_config.agent_llm],
        run_config.fallback_pricing_per_1m_tokens,
    )
    user_prompt_rate, user_completion_rate = _resolve_pricing(
        run_config.user_llm,
        model_infos[run_config.user_llm],
        run_config.fallback_pricing_per_1m_tokens,
    )

    def _execute_task(
        task_id: str,
        budget_guard: BudgetGuard,
        *,
        trial_idx: int = 0,
        trial_seed: int | None = None,
    ) -> TaskExecutionResult:
        effective_seed = run_config.seed + trial_idx if trial_seed is None else trial_seed
        task = all_tasks[task_id]
        allowlist = _derive_read_log_allowlist(task)
        # Never pass task (which carries required_documents) into bm25 environment creation.
        env_task = task if run_config.retrieval_config == "golden_retrieval" else None
        env_kwargs: dict[str, Any] = {
            "retrieval_variant": run_config.retrieval_config,
            "task": env_task,
            "read_log_allowlist": allowlist,
        }
        env = get_environment(
            retrieval_variant=run_config.retrieval_config,
            task=env_task,
            read_log_allowlist=allowlist,
        )
        tools = env.get_tools()
        domain_policy = env.get_policy()
        try:
            user_tools = env.get_user_tools(include=task.user_tools) or None
        except Exception:
            user_tools = None

        agent_llm_args = build_agent_llm_args(run_config)
        llm_client = LiteLLMClient(
            model=run_config.agent_llm,
            temperature=run_config.agent_temperature,
            prompt_price_per_1m=agent_prompt_rate,
            completion_price_per_1m=agent_completion_rate,
            extra_kwargs=agent_llm_args,
        )
        baseline_agent = BaselineBankingAgent(
            llm_client=llm_client,
            tools=[tau2_tool_to_spec(t) for t in tools],
            domain_policy=domain_policy,
            max_turns=run_config.max_turns,
            features=run_config.agent_features,
            pre_llm_call=budget_guard.check_budget,
        )
        adapter = Tau2BaselineAgentAdapter(
            tools=tools,
            domain_policy=domain_policy,
            baseline_agent=baseline_agent,
            budget_guard=budget_guard,
        )
        user_sim = UserSimulator(
            llm=run_config.user_llm,
            instructions=str(task.user_scenario),
            tools=user_tools,
            llm_args=dict(resolved_user_llm_args),
        )
        orchestrator = Orchestrator(
            domain=run_config.domain,
            agent=adapter,
            user=user_sim,
            environment=env,
            task=task,
            max_steps=run_config.orchestrator_max_steps,
            max_errors=run_config.max_errors,
            seed=effective_seed,
            # Match tau2 TextRunConfig.enforce_communication_protocol=False default so user
            # tool calls accompanied by text do not trigger premature USER_ERROR terminations.
            validate_communication=False,
        )

        start = time.perf_counter()
        error_msg: str | None = None
        sim_run = None
        aborted_for_budget = False
        try:
            budget_guard.check_budget()
            sim_run = run_simulation(
                orchestrator,
                evaluation_type=EvaluationType.ALL,
                env_kwargs=env_kwargs,
            )
        except BudgetExceededError as exc:
            error_msg = str(exc)
            aborted_for_budget = True
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - start) * 1000.0

        adapter_state = orchestrator.agent_state
        agent_state = adapter_state.agent_state if adapter_state is not None else None
        raw_tool_calls = adapter_state.tool_calls if adapter_state is not None else []
        tool_call_records = [
            ToolCallRecord(
                id=str(tc.get("id", "")),
                name=str(tc.get("name", "")),
                arguments=dict(tc.get("arguments") or {}),
                turn=tc.get("turn"),
            )
            for tc in raw_tool_calls
        ]

        agent_prompt_tokens = agent_state.total_prompt_tokens if agent_state else 0
        agent_completion_tokens = agent_state.total_completion_tokens if agent_state else 0
        agent_cached_tokens = agent_state.total_cached_tokens if agent_state else 0
        agent_cost_usd = agent_state.total_cost_usd if agent_state else Decimal("0")
        agent_actual_billed_usd = (
            agent_state.total_actual_billed_cost_usd if agent_state else Decimal("0")
        )
        agent_uncached_usd = (
            agent_state.total_uncached_estimated_cost_usd if agent_state else Decimal("0")
        )
        agent_turns = agent_state.turn_count if agent_state else 0
        stopped_reason = agent_state.stopped_reason if agent_state else None
        max_turn_prompt_tokens = agent_state.max_turn_prompt_tokens if agent_state else 0
        long_context_turns_over_100k = (
            agent_state.long_context_turns_over_100k if agent_state else 0
        )

        raw_guard_triggers = (
            [
                {
                    "turn": gt.turn,
                    "guard_type": gt.guard_type,
                    "tool_name": gt.tool_name,
                    "detail": gt.detail,
                    "recovered": gt.recovered,
                }
                for gt in agent_state.guard_triggers
            ]
            if agent_state is not None
            else []
        )
        guard_trigger_records = [
            GuardTriggerRecord(
                turn=int(gt["turn"]),
                guard_type=str(gt["guard_type"]),
                tool_name=str(gt["tool_name"]),
                detail=str(gt["detail"]),
                recovered=bool(gt["recovered"]),
            )
            for gt in raw_guard_triggers
        ]

        user_prompt_tokens = 0
        user_completion_tokens = 0
        user_cached_tokens = 0
        user_cost_usd = Decimal("0")
        user_uncached_usd = Decimal("0")
        if sim_run is not None:
            user_usage = _extract_user_usage_and_cost(
                sim_run.messages,
                user_prompt_rate=user_prompt_rate,
                user_completion_rate=user_completion_rate,
            )
            user_prompt_tokens = user_usage.prompt_tokens
            user_completion_tokens = user_usage.completion_tokens
            user_cached_tokens = user_usage.cached_tokens
            user_cost_usd = user_usage.actual_billed_cost_usd
            user_uncached_usd = user_usage.uncached_estimated_cost_usd
            try:
                if user_prompt_tokens > 0 or user_completion_tokens > 0 or user_cost_usd > 0:
                    budget_guard.record_usage(
                        source="user",
                        prompt_tokens=user_prompt_tokens,
                        completion_tokens=user_completion_tokens,
                        cost_usd=user_cost_usd,
                    )
            except BudgetExceededError as exc:
                error_msg = str(exc)
                aborted_for_budget = True

        reward = 0.0
        reward_breakdown: dict[str, float] = {}
        termination_reason = "error"
        if sim_run is not None:
            termination_reason = str(sim_run.termination_reason)
            if sim_run.reward_info is not None:
                reward = float(sim_run.reward_info.reward)
                if sim_run.reward_info.reward_breakdown:
                    reward_breakdown = {
                        getattr(k, "value", str(k)): float(v)
                        for k, v in sim_run.reward_info.reward_breakdown.items()
                    }

        passed = reward >= (1.0 - 1e-9) and error_msg is None
        task_cost_usd = agent_cost_usd + user_cost_usd
        task_actual_billed_usd = agent_actual_billed_usd + user_cost_usd
        task_uncached_usd = agent_uncached_usd + user_uncached_usd
        total_task_tokens = (
            agent_prompt_tokens
            + agent_completion_tokens
            + user_prompt_tokens
            + user_completion_tokens
        )
        total_cached_tokens = agent_cached_tokens + user_cached_tokens
        cache_hit_rate_pct = compute_cache_hit_rate_pct(
            total_cached_tokens,
            agent_prompt_tokens + user_prompt_tokens,
        )

        record = TaskTraceRecord(
            task_id=task_id,
            passed=passed,
            reward=reward,
            reward_breakdown=reward_breakdown,
            termination_reason=termination_reason,
            agent_turns=agent_turns,
            stopped_reason=stopped_reason,
            tool_calls=tool_call_records,
            latency_ms=round(latency_ms, 2),
            agent_prompt_tokens=agent_prompt_tokens,
            agent_completion_tokens=agent_completion_tokens,
            user_prompt_tokens=user_prompt_tokens,
            user_completion_tokens=user_completion_tokens,
            total_tokens=total_task_tokens,
            estimated_cost_usd=build_decimal_cost_float(task_cost_usd),
            error=error_msg,
            agent_cached_tokens=agent_cached_tokens,
            user_cached_tokens=user_cached_tokens,
            total_cached_tokens=total_cached_tokens,
            cache_hit_rate_pct=cache_hit_rate_pct,
            actual_billed_cost_usd=build_decimal_cost_float(task_actual_billed_usd),
            uncached_estimated_cost_usd=build_decimal_cost_float(task_uncached_usd),
            guard_triggers=guard_trigger_records,
            max_turn_prompt_tokens=max_turn_prompt_tokens,
            long_context_turns_over_100k=long_context_turns_over_100k,
            trial_idx=trial_idx,
            trial_seed=effective_seed,
        )
        trace_payload: dict[str, Any] = {
            "task_id": task_id,
            "trial_idx": trial_idx,
            "trial_seed": effective_seed,
            "passed": passed,
            "reward": reward,
            "reward_breakdown": reward_breakdown,
            "termination_reason": termination_reason,
            "agent_turns": agent_turns,
            "stopped_reason": stopped_reason,
            "max_turn_prompt_tokens": max_turn_prompt_tokens,
            "long_context_turns_over_100k": long_context_turns_over_100k,
            "tool_calls": raw_tool_calls,
            "guard_triggers": raw_guard_triggers,
            "latency_ms": round(latency_ms, 2),
            "tokens": {
                "agent_prompt": agent_prompt_tokens,
                "agent_completion": agent_completion_tokens,
                "agent_cached": agent_cached_tokens,
                "user_prompt": user_prompt_tokens,
                "user_completion": user_completion_tokens,
                "user_cached": user_cached_tokens,
                "total_cached": total_cached_tokens,
                "total": total_task_tokens,
            },
            "cache_hit_rate_pct": cache_hit_rate_pct,
            "cost_breakdown": {
                "agent_usd": str(agent_cost_usd),
                "user_usd": str(user_cost_usd),
                "agent_actual_billed_usd": str(agent_actual_billed_usd),
                "user_actual_billed_usd": str(user_cost_usd),
                "agent_uncached_estimated_usd": str(agent_uncached_usd),
                "user_uncached_estimated_usd": str(user_uncached_usd),
            },
            "estimated_cost_usd": build_decimal_cost_float(task_cost_usd),
            "actual_billed_cost_usd": build_decimal_cost_float(task_actual_billed_usd),
            "uncached_estimated_cost_usd": build_decimal_cost_float(task_uncached_usd),
            "error": error_msg,
            "messages": (
                [_serialize_message(m) for m in sim_run.messages] if sim_run is not None else []
            ),
            "reward_info": (
                sim_run.reward_info.model_dump()
                if sim_run is not None and sim_run.reward_info is not None
                else None
            ),
        }
        return TaskExecutionResult(
            record=record,
            trace_payload=trace_payload,
            aborted_for_budget=aborted_for_budget,
        )

    return _execute_task


def _executor_accepts_trial_kwargs(executor: TaskExecutor) -> bool:
    try:
        params = inspect.signature(executor).parameters
    except (TypeError, ValueError):
        return False
    if "trial_idx" in params or "trial_seed" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _run_eval_batch(
    *,
    repo_root: Path,
    run_config: RunConfig,
    task_ids: list[str],
    model_infos: dict[str, ModelInfo],
    output_dir: Path,
    run_id: str | None = None,
    resume_dir: Path | None = None,
    user_llm_args_override: dict[str, Any] | None = None,
    task_executor: TaskExecutor | None = None,
) -> tuple[Path, RunManifest]:
    litellm.drop_params = True
    resolved_user_llm_args = build_user_llm_args(run_config, user_llm_args_override)

    now_utc = dt.datetime.now(dt.UTC)
    created_at_utc = now_utc.isoformat()
    if resume_dir is not None:
        run_dir = resume_dir
        resolved_run_id = resume_dir.name
        existing_manifest_path = run_dir / "manifest.json"
        if existing_manifest_path.is_file():
            try:
                existing_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
                created_at_utc = str(existing_manifest.get("created_at_utc") or created_at_utc)
            except (OSError, json.JSONDecodeError):
                pass
    else:
        default_run_id = (
            f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{run_config.split}_{run_config.retrieval_config}"
        )
        resolved_run_id = run_id or default_run_id
        run_dir = output_dir / resolved_run_id

    budget_guard = BudgetGuard(
        max_run_cost_usd=run_config.budget.max_run_cost_usd,
        project_cost_ceiling_usd=run_config.budget.project_cost_ceiling_usd,
    )

    records_by_trial: dict[tuple[str, int], TaskTraceRecord] = {}
    if resume_dir is not None:
        completed_records, completed_traces = load_completed_trial_traces(run_dir)
        records_by_trial.update(completed_records)
        _seed_budget_guard_from_records(budget_guard, completed_records, completed_traces)

    executor = task_executor or _build_tau2_task_executor(
        run_config=run_config,
        task_ids=task_ids,
        model_infos=model_infos,
        resolved_user_llm_args=resolved_user_llm_args,
    )
    pass_trial_kwargs = _executor_accepts_trial_kwargs(executor)
    multi_trial = run_config.num_trials > 1

    scheduled_trials = [
        (task_id, trial_idx, run_config.seed + trial_idx)
        for trial_idx in range(run_config.num_trials)
        for task_id in task_ids
    ]

    for task_id, trial_idx, trial_seed in scheduled_trials:
        trial_key = (task_id, trial_idx)
        label = f"{task_id}][trial={trial_idx},seed={trial_seed}" if multi_trial else task_id
        if trial_key in records_by_trial:
            rec = records_by_trial[trial_key]
            print(
                f"[{label}] resumed (already completed: passed={rec.passed} "
                f"reward={rec.reward:.2f})"
            )
            continue

        result = (
            executor(task_id, budget_guard, trial_idx=trial_idx, trial_seed=trial_seed)
            if pass_trial_kwargs
            else executor(task_id, budget_guard)
        )
        normalized_payload = dict(result.trace_payload)
        normalized_payload["task_id"] = task_id
        normalized_payload["trial_idx"] = trial_idx
        normalized_payload["trial_seed"] = trial_seed
        record = result.record
        if (
            record.task_id != task_id
            or record.trial_idx != trial_idx
            or record.trial_seed != trial_seed
        ):
            record = replace(
                record,
                task_id=task_id,
                trial_idx=trial_idx,
                trial_seed=trial_seed,
            )
        records_by_trial[trial_key] = record

        write_task_trace(
            run_dir,
            task_id,
            normalized_payload,
            trial_idx=trial_idx if multi_trial else None,
        )
        manifest = _build_manifest(
            repo_root=repo_root,
            run_config=run_config,
            resolved_user_llm_args=resolved_user_llm_args,
            run_id=resolved_run_id,
            created_at_utc=created_at_utc,
            task_ids=task_ids,
            records_by_trial=records_by_trial,
            budget_guard=budget_guard,
        )
        write_manifest(run_dir, manifest)

        print(
            f"[{label}] passed={record.passed} reward={record.reward:.2f} "
            f"turns={record.agent_turns} tools={len(record.tool_calls)} "
            f"tokens={record.total_tokens} cost=${record.estimated_cost_usd:.6f}"
            + (f" error={record.error}" if record.error else "")
        )
        if record.max_turn_prompt_tokens >= 100_000:
            print(
                f"WARNING: [{label}] single-turn prompt_tokens={record.max_turn_prompt_tokens} "
                "crossed 100,000 (long-context pricing tier)."
            )

        if result.aborted_for_budget:
            print("Budget ceiling reached; aborting remaining tasks.")
            break

    final_manifest = _build_manifest(
        repo_root=repo_root,
        run_config=run_config,
        resolved_user_llm_args=resolved_user_llm_args,
        run_id=resolved_run_id,
        created_at_utc=created_at_utc,
        task_ids=task_ids,
        records_by_trial=records_by_trial,
        budget_guard=budget_guard,
    )
    write_manifest(run_dir, final_manifest)
    return run_dir, final_manifest


@dataclass(frozen=True)
class EmbeddingCacheWarmSummary:
    """Result of checking or populating the disk-backed tau2 embedding cache."""

    cache_hit: bool
    num_documents: int
    cache_dir: str
    batches: int = 0
    prompt_tokens: int = 0
    cost_usd: Decimal = Decimal("0")


def ensure_qwen_embeddings_cache(
    *,
    batch_size: int = 32,
    inter_batch_delay_s: float = 0.5,
    max_retries: int = 6,
) -> EmbeddingCacheWarmSummary:
    """Pre-warm tau2's data/.embeddings_cache in bounded batches to avoid OpenRouter 429s."""
    import numpy as np
    from openai import APIConnectionError, APIError, RateLimitError
    from tau2.domains.banking_knowledge.environment import get_knowledge_base
    from tau2.domains.banking_knowledge.retrieval import get_or_create_docs
    from tau2.knowledge.embedders import OpenRouterEmbedder
    from tau2.knowledge.embeddings_cache import get_embeddings_cache

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    documents = get_or_create_docs(get_knowledge_base())
    docs_for_cache = [{"id": doc["id"], "text": doc["text"]} for doc in documents]
    doc_ids = [doc["id"] for doc in documents]
    embedder_params = {"model": "qwen3-embedding-8b"}

    cache = get_embeddings_cache()
    cached = cache.get(docs_for_cache, "openrouter", embedder_params)
    if cached is not None:
        return EmbeddingCacheWarmSummary(
            cache_hit=True,
            num_documents=len(docs_for_cache),
            cache_dir=str(cache.cache_dir),
        )

    embedder = OpenRouterEmbedder(model="qwen3-embedding-8b", query_instruction="")
    all_batches: list[np.ndarray] = []
    total_tokens = 0
    total_cost = Decimal("0")
    num_batches = 0

    for start in range(0, len(docs_for_cache), batch_size):
        batch_texts = [doc["text"] for doc in docs_for_cache[start : start + batch_size]]
        last_exc: Exception | None = None
        response = None
        for attempt in range(max_retries):
            try:
                response = embedder.client.embeddings.create(
                    input=batch_texts,
                    model=embedder.model_api_string,
                    encoding_format=embedder.encoding_format,
                )
                break
            except (RateLimitError, APIError, APIConnectionError) as exc:
                last_exc = exc
                wait_s = max(6.0, float(2**attempt) * 2.0)
                print(
                    f"[embeddings] batch {num_batches + 1} hit {type(exc).__name__}; "
                    f"retrying in {wait_s:.1f}s..."
                )
                time.sleep(wait_s)

        if response is None:
            raise RuntimeError(
                f"Batched OpenRouter embedding failed after {max_retries} attempts: {last_exc}"
            )

        batch_vecs = np.array([item.embedding for item in response.data])
        all_batches.append(batch_vecs)
        num_batches += 1

        usage = getattr(response, "usage", None)
        if usage is not None:
            total_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            usage_dump = usage.model_dump() if hasattr(usage, "model_dump") else {}
            raw_cost = usage_dump.get("cost")
            if raw_cost is not None:
                total_cost += Decimal(str(raw_cost))

        if inter_batch_delay_s > 0 and start + batch_size < len(docs_for_cache):
            time.sleep(inter_batch_delay_s)

    embeddings = np.vstack(all_batches)
    cache.put(docs_for_cache, "openrouter", embeddings, doc_ids, embedder_params)
    return EmbeddingCacheWarmSummary(
        cache_hit=False,
        num_documents=len(docs_for_cache),
        cache_dir=str(cache.cache_dir),
        batches=num_batches,
        prompt_tokens=total_tokens,
        cost_usd=total_cost,
    )


def _parse_user_llm_args_flag(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--user-llm-args must be a JSON object.")
    return dict(parsed)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded banking-agent-reliability-lab eval.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-models-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Optional comma-separated subset of task IDs from the configured split.",
    )
    parser.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help="Existing run directory to resume; error-free completed tasks are skipped.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional explicit run directory name under --output-dir.",
    )
    parser.add_argument(
        "--user-llm-args",
        type=str,
        default=None,
        help="Optional JSON object overriding user_llm_args.",
    )
    parser.add_argument(
        "--orchestrator-max-steps",
        type=int,
        default=None,
        help="Optional override for tau2 Orchestrator max_steps (default from config or 200).",
    )
    parser.add_argument(
        "--confirm-frozen-held-out-eval",
        action="store_true",
        help="Explicit opt-in required alongside allow_held_out_eval=true to run split='held_out'.",
    )
    args = parser.parse_args()

    repo_root = _resolve_repo_root()
    bootstrap_runtime_env(repo_root)

    run_config = load_run_config(
        args.config,
        confirm_frozen_held_out_eval=args.confirm_frozen_held_out_eval,
    )
    if args.orchestrator_max_steps is not None:
        if args.orchestrator_max_steps <= 0:
            raise ValueError(
                f"--orchestrator-max-steps must be positive, got {args.orchestrator_max_steps}"
            )
        run_config = replace(run_config, orchestrator_max_steps=args.orchestrator_max_steps)

    allow_held_out = bool(
        args.confirm_frozen_held_out_eval
        and run_config.allow_held_out_eval
        and run_config.split == PROTECTED_SPLIT
    )
    if allow_held_out and not _is_agent_core_clean(repo_root):
        raise RuntimeError(
            "Refusing frozen held-out eval because src/agent_core/ has uncommitted modifications."
        )

    split_manifest = load_task_splits(run_config.splits_file)
    split_task_ids = select_task_ids(
        split_manifest,
        run_config.split,
        allow_held_out=allow_held_out,
    )
    requested_ids = args.task_ids.split(",") if args.task_ids else None
    task_ids = select_execution_task_ids(
        split_task_ids,
        requested_ids,
        split_manifest=split_manifest,
        allow_held_out=allow_held_out,
    )
    user_llm_args_override = _parse_user_llm_args_flag(args.user_llm_args)

    model_infos = check_openrouter_models([run_config.agent_llm, run_config.user_llm])
    unavailable = [slug for slug, info in model_infos.items() if not info.available]
    if unavailable:
        for slug in unavailable:
            info = model_infos[slug]
            print(
                f"ERROR: OpenRouter model {slug!r} (id={info.openrouter_id!r}) not found. "
                f"Candidates: {list(info.matching_candidates)}"
            )
        return 1

    agent_info = model_infos[run_config.agent_llm]
    if not agent_info.supports_tools:
        print(f"ERROR: Agent model {run_config.agent_llm!r} does not advertise 'tools' support.")
        return 1

    print("Verified OpenRouter models:")
    for slug, info in model_infos.items():
        extra_note = (
            f", long_context_threshold={info.long_context_threshold_tokens}"
            if info.long_context_threshold_tokens is not None
            else ""
        )
        print(
            f"  - {slug}: available={info.available}, supports_tools={info.supports_tools}, "
            f"prompt_per_1m=${info.prompt_price_per_1m}, "
            f"completion_per_1m=${info.completion_price_per_1m}{extra_note}"
        )

    if args.check_models_only:
        return 0

    if not os.environ.get("OPENROUTER_API_KEY"):
        print(
            "ERROR: OPENROUTER_API_KEY is not set. "
            "Copy .env.example to .env and set OPENROUTER_API_KEY before running live evals."
        )
        return 2

    if run_config.retrieval_config in {"qwen_embeddings", "qwen_embeddings_grep"}:
        cache_summary = ensure_qwen_embeddings_cache()
        if cache_summary.cache_hit:
            print(
                f"[embeddings] cache hit ({cache_summary.num_documents} docs) "
                f"under {cache_summary.cache_dir}"
            )
        else:
            print(
                f"[embeddings] cached {cache_summary.num_documents} docs under "
                f"{cache_summary.cache_dir} (batches={cache_summary.batches}, "
                f"prompt_tokens={cache_summary.prompt_tokens}, "
                f"cost_usd=${cache_summary.cost_usd:.6f})"
            )

    run_dir, manifest = _run_eval_batch(
        repo_root=repo_root,
        run_config=run_config,
        task_ids=task_ids,
        model_infos=model_infos,
        output_dir=args.output_dir,
        run_id=args.run_id,
        resume_dir=args.resume_dir,
        user_llm_args_override=user_llm_args_override,
    )
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "role": manifest.role,
                "retrieval_config": manifest.retrieval_config,
                "tasks_scheduled": manifest.tasks_scheduled,
                "tasks_completed": manifest.tasks_completed,
                "tasks_passed": manifest.tasks_passed,
                "total_tokens": manifest.total_tokens,
                "total_cached_tokens": manifest.total_cached_tokens,
                "cache_hit_rate_pct": manifest.cache_hit_rate_pct,
                "total_actual_billed_cost_usd": manifest.total_actual_billed_cost_usd,
                "total_uncached_estimated_cost_usd": manifest.total_uncached_estimated_cost_usd,
                "total_estimated_cost_usd": manifest.total_estimated_cost_usd,
                "guard_triggers_total": manifest.guard_triggers_total,
                "guard_triggers_recovered": manifest.guard_triggers_recovered,
                "guard_triggers_by_type": manifest.guard_triggers_by_type,
                "warnings": manifest.warnings,
                "budget_exceeded": manifest.budget_exceeded,
            },
            indent=2,
        )
    )
    return 0 if not manifest.budget_exceeded else 3


if __name__ == "__main__":
    raise SystemExit(main())
