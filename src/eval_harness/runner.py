"""CLI runner executing bounded, budget-guarded tau2-bench evaluations."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import subprocess
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from agent_core.baseline_agent import BaselineBankingAgent
from agent_core.litellm_client import LiteLLMClient, compute_token_cost_usd
from eval_harness.budget import BudgetExceededError, BudgetGuard
from eval_harness.config import ModelPricing, RunConfig, bootstrap_runtime_env, load_run_config
from eval_harness.manifest import (
    RunManifest,
    TaskTraceRecord,
    ToolCallRecord,
    build_decimal_cost_float,
    write_run_artifacts,
)
from eval_harness.openrouter import ModelInfo, check_openrouter_models
from eval_harness.splits import load_task_splits, select_task_ids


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


def _extract_user_usage_and_cost(
    messages: list[Any],
    user_prompt_rate: Decimal | None,
    user_completion_rate: Decimal | None,
) -> tuple[int, int, Decimal]:
    from tau2.data_model.message import UserMessage

    prompt_tokens = 0
    completion_tokens = 0
    total_cost = Decimal("0")

    for msg in messages:
        if not isinstance(msg, UserMessage):
            continue
        usage = msg.usage or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        prompt_tokens += p_tok
        completion_tokens += c_tok

        if msg.cost is not None and msg.cost > 0:
            total_cost += Decimal(str(msg.cost))
        elif p_tok > 0 or c_tok > 0:
            total_cost += compute_token_cost_usd(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                prompt_price_per_1m=user_prompt_rate,
                completion_price_per_1m=user_completion_rate,
            )

    return prompt_tokens, completion_tokens, total_cost


def _serialize_message(msg: Any) -> dict[str, Any]:
    if hasattr(msg, "model_dump"):
        data = msg.model_dump(exclude={"raw_data", "audio_content"})
        return dict(data)
    return {"repr": str(msg)}


def _run_smoke_batch(
    *,
    repo_root: Path,
    run_config: RunConfig,
    task_ids: list[str],
    model_infos: dict[str, ModelInfo],
    output_dir: Path,
) -> tuple[Path, RunManifest]:
    # Import tau2 only after bootstrap_runtime_env() has set TAU2_DATA_DIR.
    from tau2.domains.banking_knowledge.environment import get_environment, get_tasks
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.build import _derive_read_log_allowlist
    from tau2.runner.simulation import run_simulation
    from tau2.user.user_simulator import UserSimulator

    from eval_harness.tau2_adapter import Tau2BaselineAgentAdapter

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

    budget_guard = BudgetGuard(
        max_run_cost_usd=run_config.budget.max_run_cost_usd,
        project_cost_ceiling_usd=run_config.budget.project_cost_ceiling_usd,
    )

    results: list[TaskTraceRecord] = []
    task_traces: dict[str, dict[str, Any]] = {}

    for task_id in task_ids:
        task = all_tasks[task_id]
        allowlist = _derive_read_log_allowlist(task)
        env_kwargs: dict[str, Any] = {
            "retrieval_variant": run_config.retrieval_config,
            "task": task,
            "read_log_allowlist": allowlist,
        }
        env = get_environment(
            retrieval_variant=run_config.retrieval_config,
            task=task,
            read_log_allowlist=allowlist,
        )
        tools = env.get_tools()
        domain_policy = env.get_policy()
        try:
            user_tools = env.get_user_tools(include=task.user_tools) or None
        except Exception:
            user_tools = None

        llm_client = LiteLLMClient(
            model=run_config.agent_llm,
            temperature=run_config.temperature,
            prompt_price_per_1m=agent_prompt_rate,
            completion_price_per_1m=agent_completion_rate,
        )
        from eval_harness.tau2_adapter import tau2_tool_to_spec

        baseline_agent = BaselineBankingAgent(
            llm_client=llm_client,
            tools=[tau2_tool_to_spec(t) for t in tools],
            domain_policy=domain_policy,
            max_turns=run_config.max_turns,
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
            llm_args={"temperature": run_config.temperature},
        )
        orchestrator = Orchestrator(
            domain=run_config.domain,
            agent=adapter,
            user=user_sim,
            environment=env,
            task=task,
            max_steps=run_config.max_turns * 3,
            max_errors=run_config.max_errors,
            seed=run_config.seed,
            validate_communication=True,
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
        agent_cost_usd = agent_state.total_cost_usd if agent_state else Decimal("0")
        agent_turns = agent_state.turn_count if agent_state else 0
        stopped_reason = agent_state.stopped_reason if agent_state else None

        user_prompt_tokens = 0
        user_completion_tokens = 0
        user_cost_usd = Decimal("0")
        if sim_run is not None:
            user_prompt_tokens, user_completion_tokens, user_cost_usd = (
                _extract_user_usage_and_cost(
                    sim_run.messages,
                    user_prompt_rate=user_prompt_rate,
                    user_completion_rate=user_completion_rate,
                )
            )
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
        total_task_tokens = (
            agent_prompt_tokens
            + agent_completion_tokens
            + user_prompt_tokens
            + user_completion_tokens
        )

        results.append(
            TaskTraceRecord(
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
            )
        )

        task_traces[task_id] = {
            "task_id": task_id,
            "passed": passed,
            "reward": reward,
            "reward_breakdown": reward_breakdown,
            "termination_reason": termination_reason,
            "agent_turns": agent_turns,
            "stopped_reason": stopped_reason,
            "tool_calls": raw_tool_calls,
            "latency_ms": round(latency_ms, 2),
            "tokens": {
                "agent_prompt": agent_prompt_tokens,
                "agent_completion": agent_completion_tokens,
                "user_prompt": user_prompt_tokens,
                "user_completion": user_completion_tokens,
                "total": total_task_tokens,
            },
            "estimated_cost_usd": build_decimal_cost_float(task_cost_usd),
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

        print(
            f"[{task_id}] passed={passed} reward={reward:.2f} "
            f"turns={agent_turns} tools={len(tool_call_records)} "
            f"tokens={total_task_tokens} cost=${task_cost_usd:.6f}"
            + (f" error={error_msg}" if error_msg else "")
        )

        if aborted_for_budget:
            print("Budget ceiling reached; aborting remaining tasks.")
            break

    now_utc = dt.datetime.now(dt.UTC)
    run_id = f"{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{run_config.split}"
    total_tokens = sum(r.total_tokens for r in results)
    manifest = RunManifest(
        schema_version="1.0",
        run_id=run_id,
        created_at_utc=now_utc.isoformat(),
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
        tasks_completed=len(results),
        tasks_passed=sum(1 for r in results if r.passed),
        total_tokens=total_tokens,
        total_estimated_cost_usd=build_decimal_cost_float(budget_guard.total_cost_usd),
        budget_exceeded=budget_guard.budget_exceeded,
        results=results,
    )
    run_dir = write_run_artifacts(output_dir, manifest, task_traces)
    return run_dir, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded banking-agent-reliability-lab eval.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-models-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()

    repo_root = _resolve_repo_root()
    bootstrap_runtime_env(repo_root)

    run_config = load_run_config(args.config)
    split_manifest = load_task_splits(run_config.splits_file)
    task_ids = select_task_ids(split_manifest, run_config.split)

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
        print(
            f"  - {slug}: available={info.available}, supports_tools={info.supports_tools}, "
            f"prompt_per_1m=${info.prompt_price_per_1m}, "
            f"completion_per_1m=${info.completion_price_per_1m}"
        )

    if args.check_models_only:
        return 0

    if not os.environ.get("OPENROUTER_API_KEY"):
        print(
            "ERROR: OPENROUTER_API_KEY is not set. "
            "Copy .env.example to .env and set OPENROUTER_API_KEY before running live evals."
        )
        return 2

    run_dir, manifest = _run_smoke_batch(
        repo_root=repo_root,
        run_config=run_config,
        task_ids=task_ids,
        model_infos=model_infos,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "tasks_completed": manifest.tasks_completed,
                "tasks_passed": manifest.tasks_passed,
                "total_tokens": manifest.total_tokens,
                "total_estimated_cost_usd": manifest.total_estimated_cost_usd,
                "budget_exceeded": manifest.budget_exceeded,
            },
            indent=2,
        )
    )
    return 0 if not manifest.budget_exceeded else 3


if __name__ == "__main__":
    raise SystemExit(main())
