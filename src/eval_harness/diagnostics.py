"""Offline trace diagnostics, required-document recall, and oracle comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist
from typing import Any

from eval_harness.manifest import compute_cache_hit_rate_pct
from eval_harness.splits import PROTECTED_SPLIT, HeldOutFirewallError, load_task_splits

RETRIEVAL_TOOL_NAMES = frozenset(
    {
        "KB_search",
        "grep",
        "KB_search_bm25",
        "KB_search_dense",
    }
)

STANDARD_BANKING_TOOLS = frozenset(
    {
        "KB_search",
        "grep",
        "transfer_to_human_agents",
        "get_current_time",
        "get_user_information_by_id",
        "get_user_information_by_name",
        "get_user_information_by_email",
        "change_user_email",
        "get_referrals_by_user",
        "get_credit_card_transactions_by_user",
        "get_credit_card_accounts_by_user",
        "log_verification",
        "give_discoverable_user_tool",
        "unlock_discoverable_agent_tool",
        "call_discoverable_agent_tool",
        "list_discoverable_agent_tools",
    }
)

MUTATING_ACTION_TOOLS = frozenset(
    {
        "change_user_email",
        "log_verification",
        "give_discoverable_user_tool",
        "call_discoverable_agent_tool",
        "transfer_to_human_agents",
    }
)

KB_DOC_ID_PATTERN = re.compile(r"^\s*ID:\s*(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class TaskSignals:
    """Automated failure and behavior signals extracted from a single task trace."""

    kb_search_calls: int
    duplicate_consecutive_kb_searches: int
    direct_discoverable_tool_calls: int
    un_unlocked_discoverable_calls: int
    hit_max_turns: bool
    mutating_tool_calls: int
    premature_stop_zero_mutating_calls: bool
    grep_calls: int = 0
    guard_triggers_count: int = 0
    guard_triggers_recovered: int = 0


@dataclass(frozen=True)
class TaskDiagnostic:
    """Offline diagnostic metrics for one evaluated task."""

    task_id: str
    passed: bool
    reward: float
    reward_basis: tuple[str, ...]
    termination_reason: str
    agent_turns: int
    tool_call_count: int
    latency_ms: float
    agent_prompt_tokens: int
    agent_completion_tokens: int
    user_prompt_tokens: int
    user_completion_tokens: int
    total_tokens: int
    cost_usd: Decimal
    error: str | None
    required_doc_count: int
    retrieved_required_doc_count: int
    doc_recall: float | None
    missing_required_docs: tuple[str, ...]
    signals: TaskSignals
    cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    actual_billed_cost_usd: Decimal = Decimal("0")
    uncached_estimated_cost_usd: Decimal = Decimal("0")
    guard_triggers_by_type: dict[str, int] = field(default_factory=dict)
    trial_idx: int = 0
    trial_seed: int | None = None
    expected_action_count: int = 0
    matched_action_count: int = 0
    action_completion_rate: float | None = None
    max_turn_prompt_tokens: int = 0
    long_context_turns_over_100k: int = 0
    guard_unrecovered_details: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class RewardBasisOutcome:
    """Outcome breakdown for simulations sharing a reward_basis (e.g. DB vs. ACTION)."""

    simulations_total: int
    simulations_passed: int
    pass_rate_pct: float
    unique_tasks: int
    tasks_all_passed: int
    tasks_at_least_1_passed: int


@dataclass(frozen=True)
class RunDiagnosticsSummary:
    """Aggregate offline metrics across a run directory."""

    run_id: str
    role: str
    retrieval_config: str
    split: str
    tasks_scheduled: int
    tasks_completed: int
    tasks_passed: int
    tasks_failed: int
    tasks_errored: int
    pass_at_1_str: str
    pass_at_1_pct: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
    mean_tool_calls: float
    p95_tool_calls: float
    total_tool_calls: int
    agent_prompt_tokens: int
    agent_completion_tokens: int
    user_prompt_tokens: int
    user_completion_tokens: int
    total_tokens: int
    total_cost_usd: Decimal
    mean_cost_usd: Decimal
    mean_doc_recall: float | None
    micro_doc_recall: float | None
    tasks_with_duplicate_kb_search: int
    tasks_with_direct_discoverable_call: int
    tasks_with_un_unlocked_discoverable_call: int
    tasks_hit_max_turns: int
    tasks_premature_stop_zero_mutating: int
    per_task: tuple[TaskDiagnostic, ...]
    total_cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    total_actual_billed_cost_usd: Decimal = Decimal("0")
    total_uncached_estimated_cost_usd: Decimal = Decimal("0")
    guard_triggers_total: int = 0
    guard_triggers_recovered: int = 0
    guard_triggers_by_type: dict[str, int] = field(default_factory=dict)
    num_trials: int = 1
    unique_tasks_count: int = 0
    pass_hat_k_pct: dict[int, float] = field(default_factory=dict)
    pass_hat_1_raw: str = "0/0"
    pass_hat_4_raw: str | None = None
    tasks_all_trials_passed: int = 0
    tasks_at_least_1_passed: int = 0
    at_least_1_passed_raw: str = "0/0"
    at_least_1_passed_pct: float = 0.0
    pass_hat_1_wilson_95_pct: tuple[float, float] = (0.0, 0.0)
    pass_hat_4_wilson_95_pct: tuple[float, float] | None = None
    reward_basis_breakdown: dict[str, RewardBasisOutcome] = field(default_factory=dict)
    mean_action_completion_rate: float | None = None
    median_action_completion_rate: float | None = None
    action_completion_note: str = (
        "Internal diagnostic metric only (fraction of expected evaluation_criteria.actions "
        "matched per simulation; NOT a pass score)."
    )
    guard_recovery_rate_pct: float = 0.0
    guard_recovered_by_type: dict[str, int] = field(default_factory=dict)
    guard_unrecovered_details: tuple[dict[str, Any], ...] = ()
    simulations_over_100k_context: int = 0
    long_context_turns_over_100k: int = 0
    mean_billed_cost_per_simulation_usd: Decimal = Decimal("0")
    cost_per_successful_simulation_usd: Decimal | None = None
    agent_core_git_sha: str = ""


@dataclass(frozen=True)
class PairedTaskComparison:
    """Task-level paired comparison between two multi-trial runs."""

    task_id: str
    baseline_passes: int
    baseline_trials: int
    candidate_passes: int
    candidate_trials: int
    delta_passes: int
    baseline_mean_action_completion_rate: float | None
    candidate_mean_action_completion_rate: float | None
    baseline_mean_doc_recall: float | None
    candidate_mean_doc_recall: float | None
    baseline_guard_triggers: int
    candidate_guard_triggers: int
    baseline_guard_recovered: int
    candidate_guard_recovered: int


@dataclass(frozen=True)
class MultiTrialComparisonSummary:
    """Paired task-level comparison across baseline and candidate multi-trial runs."""

    baseline_run_id: str
    candidate_run_id: str
    candidate_more_passes: tuple[str, ...]
    tied_passing: tuple[str, ...]
    tied_zero_passes: tuple[str, ...]
    candidate_fewer_passes: tuple[str, ...]
    per_task: tuple[PairedTaskComparison, ...]


@dataclass(frozen=True)
class OracleComparisonMatrix:
    """2x2 task outcome comparison between candidate bm25 and diagnostic oracle."""

    passed_both: tuple[str, ...]
    passed_golden_only: tuple[str, ...]
    failed_both: tuple[str, ...]
    passed_bm25_only: tuple[str, ...]


_Z_95 = NormalDist().inv_cdf(0.975)


def compute_pass_hat_k(num_trials: int, success_count: int, k: int) -> float:
    """Compute tau2-bench combinatorial pass^k = C(c, k) / C(n, k) for one task."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if num_trials < k:
        raise ValueError(f"num_trials ({num_trials}) cannot be less than k ({k}).")
    if success_count < 0 or success_count > num_trials:
        raise ValueError(
            f"success_count ({success_count}) must be in [0, num_trials={num_trials}]."
        )
    if success_count < k:
        return 0.0
    return math.comb(success_count, k) / math.comb(num_trials, k)


def compute_wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval (lower_pct, upper_pct)."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, total={total}].")
    p_hat = successes / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + (z2 / total)
    center = (p_hat + (z2 / (2.0 * total))) / denom
    half_width = (
        _Z_95 * math.sqrt((p_hat * (1.0 - p_hat)) / total + (z2 / (4.0 * total * total))) / denom
    )
    low = max(0.0, center - half_width) * 100.0
    high = min(1.0, center + half_width) * 100.0
    return (round(low, 2), round(high, 2))


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Compute a linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    if percentile <= 0:
        return float(min(values))
    if percentile >= 100:
        return float(max(values))

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]

    rank = (percentile / 100.0) * (len(ordered) - 1)
    lower_idx = math.floor(rank)
    upper_idx = math.ceil(rank)
    if lower_idx == upper_idx:
        return ordered[lower_idx]
    fraction = rank - lower_idx
    return ordered[lower_idx] + (ordered[upper_idx] - ordered[lower_idx]) * fraction


def _normalize_query(query: Any) -> str:
    return " ".join(str(query or "").strip().lower().split())


def _extract_tool_responses_by_id(trace: Mapping[str, Any]) -> dict[str, str]:
    responses: dict[str, str] = {}
    for msg in trace.get("messages") or []:
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") == "tool" and msg.get("id"):
            responses[str(msg["id"])] = str(msg.get("content") or "")
    return responses


def _collect_tool_calls(trace: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_calls = trace.get("tool_calls") or []
    if raw_calls:
        return [dict(tc) for tc in raw_calls if isinstance(tc, Mapping)]

    collected: list[dict[str, Any]] = []
    for msg in trace.get("messages") or []:
        if not isinstance(msg, Mapping) or msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, Mapping):
                collected.append(dict(tc))
    return collected


def extract_kb_retrieved_doc_ids(trace: Mapping[str, Any]) -> set[str]:
    """Extract document IDs returned by KB_search and grep tool responses in a trace."""
    tool_calls = _collect_tool_calls(trace)
    kb_call_ids = {
        str(tc["id"])
        for tc in tool_calls
        if tc.get("name") in RETRIEVAL_TOOL_NAMES and tc.get("id")
    }
    if not kb_call_ids:
        return set()

    retrieved: set[str] = set()
    for msg in trace.get("messages") or []:
        if not isinstance(msg, Mapping) or msg.get("role") != "tool":
            continue
        if str(msg.get("id") or "") not in kb_call_ids:
            continue
        content = str(msg.get("content") or "")
        for match in KB_DOC_ID_PATTERN.finditer(content):
            retrieved.add(match.group(1))
    return retrieved


def _extract_task_cost_usd(trace: Mapping[str, Any]) -> Decimal:
    cost_breakdown = trace.get("cost_breakdown")
    if isinstance(cost_breakdown, Mapping) and (
        "agent_usd" in cost_breakdown or "user_usd" in cost_breakdown
    ):
        agent_usd = Decimal(str(cost_breakdown.get("agent_usd", "0")))
        user_usd = Decimal(str(cost_breakdown.get("user_usd", "0")))
        return agent_usd + user_usd
    return Decimal(str(trace.get("estimated_cost_usd", "0")))


def analyze_task_trace(
    trace: Mapping[str, Any],
    required_documents: Sequence[str] | None = None,
    *,
    expected_action_count: int | None = None,
    task_reward_basis: Sequence[str] | None = None,
) -> TaskDiagnostic:
    """Compute offline metrics, document recall, and failure signals for a task trace."""
    task_id = str(trace["task_id"])
    trial_idx = int(trace.get("trial_idx", 0) or 0)
    raw_seed = trace.get("trial_seed")
    trial_seed = int(raw_seed) if raw_seed is not None else None
    passed = bool(trace.get("passed", False))
    reward = float(trace.get("reward", 0.0))
    reward_breakdown = trace.get("reward_breakdown") or {}
    reward_info = trace.get("reward_info")
    if reward_breakdown:
        reward_basis = tuple(sorted(str(k) for k in reward_breakdown))
    elif isinstance(reward_info, Mapping) and reward_info.get("reward_basis"):
        reward_basis = tuple(sorted(str(k) for k in reward_info["reward_basis"]))
    elif task_reward_basis:
        reward_basis = tuple(sorted(str(k) for k in task_reward_basis))
    else:
        reward_basis = ()
    termination_reason = str(trace.get("termination_reason") or "unknown")
    agent_turns = int(trace.get("agent_turns", 0))
    latency_ms = float(trace.get("latency_ms", 0.0))
    error = str(trace["error"]) if trace.get("error") is not None else None
    max_turn_prompt_tokens = int(trace.get("max_turn_prompt_tokens", 0) or 0)
    long_context_turns_over_100k = int(trace.get("long_context_turns_over_100k", 0) or 0)

    if isinstance(reward_info, Mapping) and reward_info.get("action_checks"):
        checks = [c for c in reward_info["action_checks"] if isinstance(c, Mapping)]
        resolved_expected_actions = len(checks)
        matched_actions = sum(1 for c in checks if bool(c.get("action_match")))
    else:
        resolved_expected_actions = int(expected_action_count or 0)
        matched_actions = 0
    action_completion_rate = (
        (matched_actions / resolved_expected_actions) if resolved_expected_actions > 0 else None
    )

    tokens = trace.get("tokens") or {}
    agent_prompt = int(tokens.get("agent_prompt", trace.get("agent_prompt_tokens", 0)) or 0)
    agent_completion = int(
        tokens.get("agent_completion", trace.get("agent_completion_tokens", 0)) or 0
    )
    user_prompt = int(tokens.get("user_prompt", trace.get("user_prompt_tokens", 0)) or 0)
    user_completion = int(
        tokens.get("user_completion", trace.get("user_completion_tokens", 0)) or 0
    )
    total_tokens = int(
        tokens.get(
            "total",
            trace.get(
                "total_tokens", agent_prompt + agent_completion + user_prompt + user_completion
            ),
        )
        or 0
    )
    agent_cached = int(tokens.get("agent_cached", trace.get("agent_cached_tokens", 0)) or 0)
    user_cached = int(tokens.get("user_cached", trace.get("user_cached_tokens", 0)) or 0)
    cached_tokens = int(
        tokens.get("total_cached", trace.get("total_cached_tokens", agent_cached + user_cached))
        or 0
    )
    cache_hit_rate_pct = float(
        trace.get(
            "cache_hit_rate_pct",
            compute_cache_hit_rate_pct(cached_tokens, agent_prompt + user_prompt),
        )
        or 0.0
    )
    cost_usd = _extract_task_cost_usd(trace)
    actual_billed_cost_usd = Decimal(str(trace.get("actual_billed_cost_usd", cost_usd) or cost_usd))
    uncached_estimated_cost_usd = Decimal(
        str(trace.get("uncached_estimated_cost_usd", cost_usd) or cost_usd)
    )

    tool_calls = _collect_tool_calls(trace)
    tool_responses = _extract_tool_responses_by_id(trace)

    kb_search_calls = 0
    grep_calls = 0
    duplicate_consecutive_kb_searches = 0
    direct_discoverable_tool_calls = 0
    un_unlocked_discoverable_calls = 0
    mutating_tool_calls = 0
    unlocked_tools: set[str] = set()
    prev_was_kb_search = False
    prev_kb_query: str | None = None

    for tc in tool_calls:
        name = str(tc.get("name") or "")
        args = tc.get("arguments") or {}
        if not isinstance(args, Mapping):
            args = {}
        call_id = str(tc.get("id") or "")
        response_text = tool_responses.get(call_id, "")

        if name not in STANDARD_BANKING_TOOLS:
            direct_discoverable_tool_calls += 1

        if name in MUTATING_ACTION_TOOLS:
            mutating_tool_calls += 1

        if name == "grep":
            grep_calls += 1

        if name == "KB_search":
            kb_search_calls += 1
            norm_query = _normalize_query(args.get("query"))
            if prev_was_kb_search and prev_kb_query is not None and norm_query == prev_kb_query:
                duplicate_consecutive_kb_searches += 1
            prev_was_kb_search = True
            prev_kb_query = norm_query
        else:
            prev_was_kb_search = False
            prev_kb_query = None

        if name == "unlock_discoverable_agent_tool":
            target_tool = str(args.get("agent_tool_name") or "").strip()
            if target_tool and not response_text.startswith("Error:"):
                unlocked_tools.add(target_tool)
        elif name == "call_discoverable_agent_tool":
            target_tool = str(args.get("agent_tool_name") or "").strip()
            if (target_tool and target_tool not in unlocked_tools) or (
                "has not been unlocked" in response_text
            ):
                un_unlocked_discoverable_calls += 1

    stopped_reason = trace.get("stopped_reason")
    hit_max_turns = stopped_reason == "max_turns_reached" or "MAX_STEPS" in termination_reason
    premature_stop_zero_mutating_calls = (not passed) and (mutating_tool_calls == 0)

    raw_triggers = [gt for gt in (trace.get("guard_triggers") or []) if isinstance(gt, Mapping)]
    guard_triggers_by_type = dict(
        sorted(Counter(str(gt.get("guard_type") or "") for gt in raw_triggers).items())
    )
    guard_triggers_recovered = sum(1 for gt in raw_triggers if bool(gt.get("recovered", False)))
    guard_unrecovered_details = tuple(
        {
            "task_id": task_id,
            "trial_idx": trial_idx,
            "turn": int(gt.get("turn", 0)),
            "guard_type": str(gt.get("guard_type") or ""),
            "tool_name": str(gt.get("tool_name") or ""),
            "detail": str(gt.get("detail") or ""),
        }
        for gt in raw_triggers
        if not bool(gt.get("recovered", False))
    )

    req_docs = [str(doc_id) for doc_id in (required_documents or ())]
    if req_docs:
        retrieved_docs = extract_kb_retrieved_doc_ids(trace)
        matched_docs = [doc_id for doc_id in req_docs if doc_id in retrieved_docs]
        missing_docs = tuple(doc_id for doc_id in req_docs if doc_id not in retrieved_docs)
        doc_recall: float | None = len(matched_docs) / len(req_docs)
        retrieved_count = len(matched_docs)
    else:
        missing_docs = ()
        doc_recall = None
        retrieved_count = 0

    signals = TaskSignals(
        kb_search_calls=kb_search_calls,
        duplicate_consecutive_kb_searches=duplicate_consecutive_kb_searches,
        direct_discoverable_tool_calls=direct_discoverable_tool_calls,
        un_unlocked_discoverable_calls=un_unlocked_discoverable_calls,
        hit_max_turns=hit_max_turns,
        mutating_tool_calls=mutating_tool_calls,
        premature_stop_zero_mutating_calls=premature_stop_zero_mutating_calls,
        grep_calls=grep_calls,
        guard_triggers_count=len(raw_triggers),
        guard_triggers_recovered=guard_triggers_recovered,
    )

    return TaskDiagnostic(
        task_id=task_id,
        passed=passed,
        reward=reward,
        reward_basis=reward_basis,
        termination_reason=termination_reason,
        agent_turns=agent_turns,
        tool_call_count=len(tool_calls),
        latency_ms=latency_ms,
        agent_prompt_tokens=agent_prompt,
        agent_completion_tokens=agent_completion,
        user_prompt_tokens=user_prompt,
        user_completion_tokens=user_completion,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        error=error,
        required_doc_count=len(req_docs),
        retrieved_required_doc_count=retrieved_count,
        doc_recall=doc_recall,
        missing_required_docs=missing_docs,
        signals=signals,
        cached_tokens=cached_tokens,
        cache_hit_rate_pct=cache_hit_rate_pct,
        actual_billed_cost_usd=actual_billed_cost_usd,
        uncached_estimated_cost_usd=uncached_estimated_cost_usd,
        guard_triggers_by_type=guard_triggers_by_type,
        trial_idx=trial_idx,
        trial_seed=trial_seed,
        expected_action_count=resolved_expected_actions,
        matched_action_count=matched_actions,
        action_completion_rate=action_completion_rate,
        max_turn_prompt_tokens=max_turn_prompt_tokens,
        long_context_turns_over_100k=long_context_turns_over_100k,
        guard_unrecovered_details=guard_unrecovered_details,
    )


@dataclass(frozen=True)
class _OfflineTaskMetadata:
    required_documents: list[str]
    expected_action_count: int
    reward_basis: tuple[str, ...]


def _load_task_metadata_offline(
    task_ids: Sequence[str],
    tasks_dir: Path,
) -> dict[str, _OfflineTaskMetadata]:
    meta_by_task: dict[str, _OfflineTaskMetadata] = {}
    for task_id in task_ids:
        task_path = tasks_dir / f"{task_id}.json"
        if not task_path.is_file():
            raise FileNotFoundError(f"Task JSON not found for offline recall: {task_path}")
        raw = json.loads(task_path.read_text(encoding="utf-8"))
        eval_criteria = raw.get("evaluation_criteria") or {}
        meta_by_task[task_id] = _OfflineTaskMetadata(
            required_documents=[str(d) for d in (raw.get("required_documents") or [])],
            expected_action_count=len(eval_criteria.get("actions") or []),
            reward_basis=tuple(sorted(str(x) for x in (eval_criteria.get("reward_basis") or []))),
        )
    return meta_by_task


def _resolve_trial_trace_path(traces_dir: Path, task_id: str, trial_idx: int) -> Path | None:
    trial_path = traces_dir / f"{task_id}__trial_{trial_idx}.json"
    if trial_path.is_file():
        return trial_path
    if trial_idx == 0:
        legacy_path = traces_dir / f"{task_id}.json"
        if legacy_path.is_file():
            return legacy_path
    return None


def analyze_run_dir(
    run_dir: Path,
    *,
    tasks_dir: Path | None = None,
    splits_file: Path | None = None,
    confirm_frozen_held_out_eval: bool = False,
) -> RunDiagnosticsSummary:
    """Analyze a persisted evaluation run directory offline."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    split_name = str(manifest.get("split") or "unknown")
    if split_name == PROTECTED_SPLIT and not confirm_frozen_held_out_eval:
        raise HeldOutFirewallError(
            "Refusing to analyze a 'held_out' run manifest under the Dev/Held-Out firewall "
            "(pass confirm_frozen_held_out_eval=True / --confirm-frozen-held-out-eval to unlock)."
        )

    task_ids = [str(tid) for tid in (manifest.get("task_ids") or [])]
    if splits_file is not None and splits_file.is_file() and not confirm_frozen_held_out_eval:
        split_manifest = load_task_splits(splits_file)
        protected_ids = set(split_manifest.splits.get(PROTECTED_SPLIT, ()))
        leaked = [tid for tid in task_ids if tid in protected_ids]
        if leaked:
            raise HeldOutFirewallError(
                f"Manifest references held_out task(s) {leaked}, blocked by firewall."
            )

    task_meta_by_id: dict[str, _OfflineTaskMetadata] = {}
    if tasks_dir is not None:
        task_meta_by_id = _load_task_metadata_offline(task_ids, tasks_dir)

    num_trials = max(1, int(manifest.get("num_trials") or 1))
    traces_dir = run_dir / "traces"
    per_task_list: list[TaskDiagnostic] = []
    for trial_idx in range(num_trials):
        for task_id in task_ids:
            trace_path = _resolve_trial_trace_path(traces_dir, task_id, trial_idx)
            if trace_path is None:
                continue
            trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
            if "trial_idx" not in trace_payload:
                trace_payload["trial_idx"] = trial_idx
            task_meta = task_meta_by_id.get(task_id)
            per_task_list.append(
                analyze_task_trace(
                    trace_payload,
                    required_documents=task_meta.required_documents if task_meta else None,
                    expected_action_count=task_meta.expected_action_count if task_meta else None,
                    task_reward_basis=task_meta.reward_basis if task_meta else None,
                )
            )

    tasks_scheduled = int(manifest.get("tasks_scheduled") or (len(task_ids) * num_trials))
    tasks_completed = len(per_task_list)
    tasks_passed = sum(1 for t in per_task_list if t.passed)
    tasks_errored = sum(1 for t in per_task_list if t.error is not None)
    tasks_failed = tasks_completed - tasks_passed

    denom = tasks_scheduled if tasks_scheduled > 0 else tasks_completed
    pass_at_1_pct = (tasks_passed / denom) * 100.0 if denom > 0 else 0.0
    pass_at_1_str = f"{tasks_passed}/{denom}"

    latencies = [t.latency_ms for t in per_task_list]
    tool_counts = [float(t.tool_call_count) for t in per_task_list]
    total_tool_calls = sum(t.tool_call_count for t in per_task_list)

    agent_prompt = sum(t.agent_prompt_tokens for t in per_task_list)
    agent_completion = sum(t.agent_completion_tokens for t in per_task_list)
    user_prompt = sum(t.user_prompt_tokens for t in per_task_list)
    user_completion = sum(t.user_completion_tokens for t in per_task_list)
    total_tokens = sum(t.total_tokens for t in per_task_list)

    total_cost_usd = sum((t.cost_usd for t in per_task_list), Decimal("0"))
    mean_cost_usd = (
        (total_cost_usd / Decimal(tasks_completed)) if tasks_completed > 0 else Decimal("0")
    )

    recalls = [t.doc_recall for t in per_task_list if t.doc_recall is not None]
    total_req_docs = sum(t.required_doc_count for t in per_task_list)
    total_ret_docs = sum(t.retrieved_required_doc_count for t in per_task_list)
    mean_doc_recall = (sum(recalls) / len(recalls)) if recalls else None
    micro_doc_recall = (total_ret_docs / total_req_docs) if total_req_docs > 0 else None

    total_cached_tokens = sum(t.cached_tokens for t in per_task_list)
    total_actual_billed_cost_usd = sum(
        (t.actual_billed_cost_usd for t in per_task_list), Decimal("0")
    )
    total_uncached_estimated_cost_usd = sum(
        (t.uncached_estimated_cost_usd for t in per_task_list), Decimal("0")
    )
    guard_counter: Counter[str] = Counter()
    guard_recovered_counter: Counter[str] = Counter()
    unrecovered_details: list[dict[str, Any]] = []
    for t in per_task_list:
        guard_counter.update(t.guard_triggers_by_type)
        unrec_by_type = Counter(str(item["guard_type"]) for item in t.guard_unrecovered_details)
        for gtype, count in t.guard_triggers_by_type.items():
            guard_recovered_counter[gtype] += max(0, count - unrec_by_type.get(gtype, 0))
        unrecovered_details.extend(t.guard_unrecovered_details)
    guard_triggers_total = sum(t.signals.guard_triggers_count for t in per_task_list)
    guard_triggers_recovered = sum(t.signals.guard_triggers_recovered for t in per_task_list)
    guard_recovery_rate_pct = (
        round((guard_triggers_recovered / guard_triggers_total) * 100.0, 2)
        if guard_triggers_total > 0
        else 0.0
    )

    ordered_task_ids = task_ids if task_ids else sorted({t.task_id for t in per_task_list})
    unique_tasks_count = len(ordered_task_ids)
    by_task: dict[str, list[TaskDiagnostic]] = {tid: [] for tid in ordered_task_ids}
    for t in per_task_list:
        by_task.setdefault(t.task_id, []).append(t)

    pass_hat_k_pct: dict[int, float] = {}
    for k in range(1, num_trials + 1):
        task_scores = [
            compute_pass_hat_k(
                len(by_task[tid]),
                sum(1 for t in by_task[tid] if t.passed),
                k,
            )
            for tid in ordered_task_ids
            if len(by_task[tid]) >= k
        ]
        if task_scores:
            pass_hat_k_pct[k] = round((sum(task_scores) / len(task_scores)) * 100.0, 2)
        else:
            pass_hat_k_pct[k] = 0.0

    tasks_all_trials_passed = sum(
        1
        for tid in ordered_task_ids
        if len(by_task[tid]) >= num_trials and all(t.passed for t in by_task[tid])
    )
    tasks_at_least_1_passed = sum(
        1 for tid in ordered_task_ids if any(t.passed for t in by_task[tid])
    )
    pass_hat_4_raw = f"{tasks_all_trials_passed}/{unique_tasks_count}" if num_trials >= 4 else None
    at_least_1_passed_raw = f"{tasks_at_least_1_passed}/{unique_tasks_count}"
    at_least_1_passed_pct = (
        round((tasks_at_least_1_passed / unique_tasks_count) * 100.0, 2)
        if unique_tasks_count > 0
        else 0.0
    )
    pass_hat_1_wilson = compute_wilson_ci_95(tasks_passed, denom)
    pass_hat_4_wilson = (
        compute_wilson_ci_95(tasks_all_trials_passed, unique_tasks_count)
        if num_trials >= 4
        else None
    )

    by_basis: dict[str, list[TaskDiagnostic]] = {}
    for t in per_task_list:
        basis_key = "+".join(t.reward_basis) if t.reward_basis else "UNKNOWN"
        by_basis.setdefault(basis_key, []).append(t)
    reward_basis_breakdown: dict[str, RewardBasisOutcome] = {}
    for basis_key in sorted(by_basis):
        sims = by_basis[basis_key]
        basis_tasks = sorted({t.task_id for t in sims})
        sims_by_task: dict[str, list[TaskDiagnostic]] = {tid: [] for tid in basis_tasks}
        for t in sims:
            sims_by_task[t.task_id].append(t)
        sims_passed = sum(1 for t in sims if t.passed)
        reward_basis_breakdown[basis_key] = RewardBasisOutcome(
            simulations_total=len(sims),
            simulations_passed=sims_passed,
            pass_rate_pct=round((sims_passed / len(sims)) * 100.0, 2) if sims else 0.0,
            unique_tasks=len(basis_tasks),
            tasks_all_passed=sum(
                1
                for tid in basis_tasks
                if len(sims_by_task[tid]) >= num_trials and all(t.passed for t in sims_by_task[tid])
            ),
            tasks_at_least_1_passed=sum(
                1 for tid in basis_tasks if any(t.passed for t in sims_by_task[tid])
            ),
        )

    action_rates = [
        t.action_completion_rate for t in per_task_list if t.action_completion_rate is not None
    ]
    mean_action_completion_rate = (
        round(sum(action_rates) / len(action_rates), 4) if action_rates else None
    )
    median_action_completion_rate = (
        round(compute_percentile(action_rates, 50.0), 4) if action_rates else None
    )

    simulations_over_100k_context = sum(
        1
        for t in per_task_list
        if t.max_turn_prompt_tokens >= 100_000 or t.long_context_turns_over_100k > 0
    )
    long_context_turns_over_100k = sum(t.long_context_turns_over_100k for t in per_task_list)
    mean_billed_cost_per_simulation_usd = (
        (total_actual_billed_cost_usd / Decimal(tasks_completed))
        if tasks_completed > 0
        else Decimal("0")
    )
    cost_per_successful_simulation_usd = (
        (total_actual_billed_cost_usd / Decimal(tasks_passed)) if tasks_passed > 0 else None
    )

    return RunDiagnosticsSummary(
        run_id=str(manifest.get("run_id") or run_dir.name),
        role=str(manifest.get("role") or "candidate_eval"),
        retrieval_config=str(manifest.get("retrieval_config") or "unknown"),
        split=split_name,
        tasks_scheduled=tasks_scheduled,
        tasks_completed=tasks_completed,
        tasks_passed=tasks_passed,
        tasks_failed=tasks_failed,
        tasks_errored=tasks_errored,
        pass_at_1_str=pass_at_1_str,
        pass_at_1_pct=round(pass_at_1_pct, 2),
        p50_latency_ms=round(compute_percentile(latencies, 50.0), 2),
        p95_latency_ms=round(compute_percentile(latencies, 95.0), 2),
        mean_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        mean_tool_calls=round(sum(tool_counts) / len(tool_counts), 2) if tool_counts else 0.0,
        p95_tool_calls=round(compute_percentile(tool_counts, 95.0), 2),
        total_tool_calls=total_tool_calls,
        agent_prompt_tokens=agent_prompt,
        agent_completion_tokens=agent_completion,
        user_prompt_tokens=user_prompt,
        user_completion_tokens=user_completion,
        total_tokens=total_tokens,
        total_cost_usd=total_cost_usd,
        mean_cost_usd=mean_cost_usd,
        mean_doc_recall=round(mean_doc_recall, 4) if mean_doc_recall is not None else None,
        micro_doc_recall=round(micro_doc_recall, 4) if micro_doc_recall is not None else None,
        tasks_with_duplicate_kb_search=sum(
            1 for t in per_task_list if t.signals.duplicate_consecutive_kb_searches > 0
        ),
        tasks_with_direct_discoverable_call=sum(
            1 for t in per_task_list if t.signals.direct_discoverable_tool_calls > 0
        ),
        tasks_with_un_unlocked_discoverable_call=sum(
            1 for t in per_task_list if t.signals.un_unlocked_discoverable_calls > 0
        ),
        tasks_hit_max_turns=sum(1 for t in per_task_list if t.signals.hit_max_turns),
        tasks_premature_stop_zero_mutating=sum(
            1 for t in per_task_list if t.signals.premature_stop_zero_mutating_calls
        ),
        per_task=tuple(per_task_list),
        total_cached_tokens=total_cached_tokens,
        cache_hit_rate_pct=compute_cache_hit_rate_pct(
            total_cached_tokens, agent_prompt + user_prompt
        ),
        total_actual_billed_cost_usd=total_actual_billed_cost_usd,
        total_uncached_estimated_cost_usd=total_uncached_estimated_cost_usd,
        guard_triggers_total=guard_triggers_total,
        guard_triggers_recovered=guard_triggers_recovered,
        guard_triggers_by_type=dict(sorted(guard_counter.items())),
        num_trials=num_trials,
        unique_tasks_count=unique_tasks_count,
        pass_hat_k_pct=pass_hat_k_pct,
        pass_hat_1_raw=pass_at_1_str,
        pass_hat_4_raw=pass_hat_4_raw,
        tasks_all_trials_passed=tasks_all_trials_passed,
        tasks_at_least_1_passed=tasks_at_least_1_passed,
        at_least_1_passed_raw=at_least_1_passed_raw,
        at_least_1_passed_pct=at_least_1_passed_pct,
        pass_hat_1_wilson_95_pct=pass_hat_1_wilson,
        pass_hat_4_wilson_95_pct=pass_hat_4_wilson,
        reward_basis_breakdown=reward_basis_breakdown,
        mean_action_completion_rate=mean_action_completion_rate,
        median_action_completion_rate=median_action_completion_rate,
        guard_recovery_rate_pct=guard_recovery_rate_pct,
        guard_recovered_by_type=dict(sorted(guard_recovered_counter.items())),
        guard_unrecovered_details=tuple(unrecovered_details),
        simulations_over_100k_context=simulations_over_100k_context,
        long_context_turns_over_100k=long_context_turns_over_100k,
        mean_billed_cost_per_simulation_usd=mean_billed_cost_per_simulation_usd,
        cost_per_successful_simulation_usd=cost_per_successful_simulation_usd,
        agent_core_git_sha=str(manifest.get("agent_core_git_sha") or ""),
    )


def compare_multi_trial_runs(
    baseline_summary: RunDiagnosticsSummary,
    candidate_summary: RunDiagnosticsSummary,
) -> MultiTrialComparisonSummary:
    """Compare baseline (e.g. H0) and candidate (e.g. H2) across shared multi-trial tasks."""
    baseline_by_id: dict[str, list[TaskDiagnostic]] = {}
    for t in baseline_summary.per_task:
        baseline_by_id.setdefault(t.task_id, []).append(t)

    candidate_by_id: dict[str, list[TaskDiagnostic]] = {}
    for t in candidate_summary.per_task:
        candidate_by_id.setdefault(t.task_id, []).append(t)

    shared_ids = sorted(set(baseline_by_id) & set(candidate_by_id))
    candidate_more: list[str] = []
    tied_passing: list[str] = []
    tied_zero: list[str] = []
    candidate_fewer: list[str] = []
    per_task: list[PairedTaskComparison] = []

    for task_id in shared_ids:
        b_trials = baseline_by_id[task_id]
        c_trials = candidate_by_id[task_id]
        b_passes = sum(1 for t in b_trials if t.passed)
        c_passes = sum(1 for t in c_trials if t.passed)
        delta = c_passes - b_passes
        if delta > 0:
            candidate_more.append(task_id)
        elif delta < 0:
            candidate_fewer.append(task_id)
        elif c_passes > 0:
            tied_passing.append(task_id)
        else:
            tied_zero.append(task_id)

        b_actions = [
            t.action_completion_rate for t in b_trials if t.action_completion_rate is not None
        ]
        c_actions = [
            t.action_completion_rate for t in c_trials if t.action_completion_rate is not None
        ]
        b_recalls = [t.doc_recall for t in b_trials if t.doc_recall is not None]
        c_recalls = [t.doc_recall for t in c_trials if t.doc_recall is not None]

        per_task.append(
            PairedTaskComparison(
                task_id=task_id,
                baseline_passes=b_passes,
                baseline_trials=len(b_trials),
                candidate_passes=c_passes,
                candidate_trials=len(c_trials),
                delta_passes=delta,
                baseline_mean_action_completion_rate=(
                    round(sum(b_actions) / len(b_actions), 4) if b_actions else None
                ),
                candidate_mean_action_completion_rate=(
                    round(sum(c_actions) / len(c_actions), 4) if c_actions else None
                ),
                baseline_mean_doc_recall=(
                    round(sum(b_recalls) / len(b_recalls), 4) if b_recalls else None
                ),
                candidate_mean_doc_recall=(
                    round(sum(c_recalls) / len(c_recalls), 4) if c_recalls else None
                ),
                baseline_guard_triggers=sum(t.signals.guard_triggers_count for t in b_trials),
                candidate_guard_triggers=sum(t.signals.guard_triggers_count for t in c_trials),
                baseline_guard_recovered=sum(t.signals.guard_triggers_recovered for t in b_trials),
                candidate_guard_recovered=sum(t.signals.guard_triggers_recovered for t in c_trials),
            )
        )

    return MultiTrialComparisonSummary(
        baseline_run_id=baseline_summary.run_id,
        candidate_run_id=candidate_summary.run_id,
        candidate_more_passes=tuple(candidate_more),
        tied_passing=tuple(tied_passing),
        tied_zero_passes=tuple(tied_zero),
        candidate_fewer_passes=tuple(candidate_fewer),
        per_task=tuple(per_task),
    )


def compare_bm25_and_oracle(
    bm25_summary: RunDiagnosticsSummary,
    oracle_summary: RunDiagnosticsSummary,
) -> OracleComparisonMatrix:
    """Compare bm25 baseline and golden_retrieval diagnostic oracle across shared tasks."""
    if oracle_summary.role != "diagnostic_oracle":
        raise ValueError(
            f"Expected oracle_summary.role == 'diagnostic_oracle', got {oracle_summary.role!r}."
        )

    bm25_by_id = {t.task_id: t.passed for t in bm25_summary.per_task}
    oracle_by_id = {t.task_id: t.passed for t in oracle_summary.per_task}
    shared_ids = sorted(set(bm25_by_id) & set(oracle_by_id))

    passed_both: list[str] = []
    passed_golden_only: list[str] = []
    failed_both: list[str] = []
    passed_bm25_only: list[str] = []

    for task_id in shared_ids:
        b_pass = bm25_by_id[task_id]
        o_pass = oracle_by_id[task_id]
        if b_pass and o_pass:
            passed_both.append(task_id)
        elif o_pass and not b_pass:
            passed_golden_only.append(task_id)
        elif not b_pass and not o_pass:
            failed_both.append(task_id)
        else:
            passed_bm25_only.append(task_id)

    return OracleComparisonMatrix(
        passed_both=tuple(passed_both),
        passed_golden_only=tuple(passed_golden_only),
        failed_both=tuple(failed_both),
        passed_bm25_only=tuple(passed_bm25_only),
    )


def summary_to_dict(summary: RunDiagnosticsSummary) -> dict[str, Any]:
    """Convert RunDiagnosticsSummary to a JSON-serializable dictionary."""
    data = asdict(summary)
    data["total_cost_usd"] = f"{summary.total_cost_usd:.6f}"
    data["mean_cost_usd"] = f"{summary.mean_cost_usd:.6f}"
    data["total_actual_billed_cost_usd"] = f"{summary.total_actual_billed_cost_usd:.6f}"
    data["total_uncached_estimated_cost_usd"] = f"{summary.total_uncached_estimated_cost_usd:.6f}"
    data["mean_billed_cost_per_simulation_usd"] = (
        f"{summary.mean_billed_cost_per_simulation_usd:.6f}"
    )
    data["cost_per_successful_simulation_usd"] = (
        f"{summary.cost_per_successful_simulation_usd:.6f}"
        if summary.cost_per_successful_simulation_usd is not None
        else None
    )
    for task_entry, orig in zip(data["per_task"], summary.per_task, strict=True):
        task_entry["cost_usd"] = f"{orig.cost_usd:.6f}"
        task_entry["actual_billed_cost_usd"] = f"{orig.actual_billed_cost_usd:.6f}"
        task_entry["uncached_estimated_cost_usd"] = f"{orig.uncached_estimated_cost_usd:.6f}"
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze evaluation run traces offline.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--compare-oracle-dir", type=Path, default=None)
    parser.add_argument("--compare-run-dir", type=Path, default=None)
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        default=None,
        help="Optional tasks dir for offline required_documents recall calculation.",
    )
    parser.add_argument(
        "--splits-file",
        type=Path,
        default=Path("configs/task_splits.json"),
    )
    parser.add_argument(
        "--confirm-frozen-held-out-eval",
        action="store_true",
        help="Explicit opt-in required to analyze frozen 'held_out' run artifacts.",
    )
    args = parser.parse_args()

    summary = analyze_run_dir(
        args.run_dir,
        tasks_dir=args.tasks_dir,
        splits_file=args.splits_file,
        confirm_frozen_held_out_eval=args.confirm_frozen_held_out_eval,
    )
    output: dict[str, Any] = {"run_summary": summary_to_dict(summary)}
    if args.compare_oracle_dir is not None:
        oracle_summary = analyze_run_dir(
            args.compare_oracle_dir,
            tasks_dir=args.tasks_dir,
            splits_file=args.splits_file,
            confirm_frozen_held_out_eval=args.confirm_frozen_held_out_eval,
        )
        matrix = compare_bm25_and_oracle(summary, oracle_summary)
        output["oracle_summary"] = summary_to_dict(oracle_summary)
        output["comparison_matrix"] = asdict(matrix)
    if args.compare_run_dir is not None:
        candidate_summary = analyze_run_dir(
            args.compare_run_dir,
            tasks_dir=args.tasks_dir,
            splits_file=args.splits_file,
            confirm_frozen_held_out_eval=args.confirm_frozen_held_out_eval,
        )
        comparison = compare_multi_trial_runs(summary, candidate_summary)
        output["candidate_summary"] = summary_to_dict(candidate_summary)
        output["multi_trial_comparison"] = asdict(comparison)

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
