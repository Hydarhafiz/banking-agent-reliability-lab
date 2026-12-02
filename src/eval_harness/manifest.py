"""Structured JSON run manifest and atomic per-task trace writer."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any


def _quantize_usd(amount: Decimal) -> float:
    return float(amount.quantize(Decimal("0.000001")))


def compute_cache_hit_rate_pct(cached_tokens: int, prompt_tokens: int) -> float:
    """Compute prompt cache hit rate percentage rounded to two decimal places."""
    if prompt_tokens <= 0 or cached_tokens <= 0:
        return 0.0
    return round((cached_tokens / prompt_tokens) * 100.0, 2)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return path


@dataclass(frozen=True)
class ToolCallRecord:
    """Serialized tool invocation captured during a task run."""

    id: str
    name: str
    arguments: dict[str, Any]
    turn: int | None = None


@dataclass(frozen=True)
class GuardTriggerRecord:
    """Serialized guardrail intervention record captured during a task run."""

    turn: int
    guard_type: str
    tool_name: str
    detail: str
    recovered: bool = False


@dataclass(frozen=True)
class TaskTraceRecord:
    """Per-task summary metrics included in the run manifest."""

    task_id: str
    passed: bool
    reward: float
    reward_breakdown: dict[str, float]
    termination_reason: str
    agent_turns: int
    stopped_reason: str | None
    tool_calls: list[ToolCallRecord]
    latency_ms: float
    agent_prompt_tokens: int
    agent_completion_tokens: int
    user_prompt_tokens: int
    user_completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    error: str | None = None
    agent_cached_tokens: int = 0
    user_cached_tokens: int = 0
    total_cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    actual_billed_cost_usd: float = 0.0
    uncached_estimated_cost_usd: float = 0.0
    guard_triggers: list[GuardTriggerRecord] = field(default_factory=list)
    max_turn_prompt_tokens: int = 0
    long_context_turns_over_100k: int = 0
    trial_idx: int = 0
    trial_seed: int | None = None


@dataclass(frozen=True)
class RunManifest:
    """Top-level structured manifest for an evaluation run."""

    schema_version: str
    run_id: str
    created_at_utc: str
    git_commit: str
    tau2_version: str
    tau2_commit: str
    domain: str
    retrieval_config: str
    split: str
    seed: int
    num_trials: int
    agent_llm: str
    user_llm: str
    max_turns: int
    max_run_cost_usd: float
    project_cost_ceiling_usd: float
    task_ids: list[str]
    tasks_completed: int
    tasks_passed: int
    total_tokens: int
    total_estimated_cost_usd: float
    budget_exceeded: bool
    results: list[TaskTraceRecord]
    role: str = "candidate_eval"
    agent_temperature: float | None = 0.0
    agent_llm_args: dict[str, Any] = field(default_factory=dict)
    user_llm_args: dict[str, Any] = field(default_factory=dict)
    tasks_scheduled: int = 0
    agent_features: dict[str, Any] = field(default_factory=dict)
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    total_actual_billed_cost_usd: float = 0.0
    total_uncached_estimated_cost_usd: float = 0.0
    guard_triggers_total: int = 0
    guard_triggers_recovered: int = 0
    guard_triggers_by_type: dict[str, int] = field(default_factory=dict)
    orchestrator_max_steps: int = 200
    warnings: list[str] = field(default_factory=list)
    agent_core_git_sha: str = ""
    agent_core_last_commit: str = ""


_TRIAL_TRACE_STEM_RE = re.compile(r"^(.+)__trial_(\d+)$")


def build_decimal_cost_float(amount: Decimal) -> float:
    """Convert an exact Decimal USD amount to a 6-decimal-place JSON float."""
    return _quantize_usd(amount)


def write_task_trace(
    run_dir: Path,
    task_id: str,
    trace_payload: Mapping[str, Any],
    *,
    trial_idx: int | None = None,
) -> Path:
    """Atomically write a task trace JSON under run_dir/traces/."""
    filename = f"{task_id}.json" if trial_idx is None else f"{task_id}__trial_{trial_idx}.json"
    trace_path = run_dir / "traces" / filename
    return _atomic_write_json(trace_path, dict(trace_payload))


def write_manifest(run_dir: Path, manifest: RunManifest) -> Path:
    """Atomically write run_dir/manifest.json."""
    manifest_path = run_dir / "manifest.json"
    return _atomic_write_json(manifest_path, asdict(manifest))


def trace_payload_to_record(trace_payload: Mapping[str, Any]) -> TaskTraceRecord:
    """Reconstruct a TaskTraceRecord from a persisted per-task trace JSON object."""
    tokens = trace_payload.get("tokens") or {}
    agent_prompt = int(tokens.get("agent_prompt", trace_payload.get("agent_prompt_tokens", 0)) or 0)
    agent_completion = int(
        tokens.get("agent_completion", trace_payload.get("agent_completion_tokens", 0)) or 0
    )
    user_prompt = int(tokens.get("user_prompt", trace_payload.get("user_prompt_tokens", 0)) or 0)
    user_completion = int(
        tokens.get("user_completion", trace_payload.get("user_completion_tokens", 0)) or 0
    )
    agent_cached = int(tokens.get("agent_cached", trace_payload.get("agent_cached_tokens", 0)) or 0)
    user_cached = int(tokens.get("user_cached", trace_payload.get("user_cached_tokens", 0)) or 0)
    total_cached = int(
        tokens.get(
            "total_cached",
            trace_payload.get("total_cached_tokens", agent_cached + user_cached),
        )
        or 0
    )
    total_tokens = int(
        tokens.get(
            "total",
            trace_payload.get(
                "total_tokens",
                agent_prompt + agent_completion + user_prompt + user_completion,
            ),
        )
        or 0
    )
    cache_hit_rate = float(
        trace_payload.get(
            "cache_hit_rate_pct",
            compute_cache_hit_rate_pct(total_cached, agent_prompt + user_prompt),
        )
        or 0.0
    )

    estimated_cost = float(trace_payload.get("estimated_cost_usd", 0.0))
    actual_billed = float(
        trace_payload.get("actual_billed_cost_usd", estimated_cost) or estimated_cost
    )
    uncached_estimated = float(
        trace_payload.get("uncached_estimated_cost_usd", estimated_cost) or estimated_cost
    )

    tool_calls = [
        ToolCallRecord(
            id=str(tc.get("id", "")),
            name=str(tc.get("name", "")),
            arguments=dict(tc.get("arguments") or {}),
            turn=tc.get("turn"),
        )
        for tc in (trace_payload.get("tool_calls") or [])
    ]

    guard_triggers = [
        GuardTriggerRecord(
            turn=int(gt.get("turn", 0)),
            guard_type=str(gt.get("guard_type", "")),
            tool_name=str(gt.get("tool_name", "")),
            detail=str(gt.get("detail", "")),
            recovered=bool(gt.get("recovered", False)),
        )
        for gt in (trace_payload.get("guard_triggers") or [])
        if isinstance(gt, Mapping)
    ]

    reward_breakdown = {
        str(k): float(v) for k, v in (trace_payload.get("reward_breakdown") or {}).items()
    }

    return TaskTraceRecord(
        task_id=str(trace_payload["task_id"]),
        passed=bool(trace_payload["passed"]),
        reward=float(trace_payload.get("reward", 0.0)),
        reward_breakdown=reward_breakdown,
        termination_reason=str(trace_payload.get("termination_reason", "unknown")),
        agent_turns=int(trace_payload.get("agent_turns", 0)),
        stopped_reason=trace_payload.get("stopped_reason"),
        tool_calls=tool_calls,
        latency_ms=float(trace_payload.get("latency_ms", 0.0)),
        agent_prompt_tokens=agent_prompt,
        agent_completion_tokens=agent_completion,
        user_prompt_tokens=user_prompt,
        user_completion_tokens=user_completion,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost,
        error=trace_payload.get("error"),
        agent_cached_tokens=agent_cached,
        user_cached_tokens=user_cached,
        total_cached_tokens=total_cached,
        cache_hit_rate_pct=cache_hit_rate,
        actual_billed_cost_usd=actual_billed,
        uncached_estimated_cost_usd=uncached_estimated,
        guard_triggers=guard_triggers,
        max_turn_prompt_tokens=int(trace_payload.get("max_turn_prompt_tokens", 0) or 0),
        long_context_turns_over_100k=int(trace_payload.get("long_context_turns_over_100k", 0) or 0),
        trial_idx=int(trace_payload.get("trial_idx", 0) or 0),
        trial_seed=(
            int(trace_payload["trial_seed"])
            if trace_payload.get("trial_seed") is not None
            else None
        ),
    )


def _resolve_trace_trial_idx(trace_file: Path, payload: Mapping[str, Any]) -> int:
    raw_trial_idx = payload.get("trial_idx")
    if raw_trial_idx is not None:
        return int(raw_trial_idx)
    match = _TRIAL_TRACE_STEM_RE.match(trace_file.stem)
    if match is not None:
        return int(match.group(2))
    return 0


def load_completed_trial_traces(
    run_dir: Path,
) -> tuple[dict[tuple[str, int], TaskTraceRecord], dict[tuple[str, int], dict[str, Any]]]:
    """Load error-free completed (task_id, trial_idx) records and traces from a run directory."""
    traces_dir = run_dir / "traces"
    records: dict[tuple[str, int], TaskTraceRecord] = {}
    traces: dict[tuple[str, int], dict[str, Any]] = {}
    if not traces_dir.is_dir():
        return records, traces

    for trace_file in sorted(traces_dir.glob("*.json")):
        try:
            payload = json.loads(trace_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "task_id" not in payload:
            continue
        # Retry any simulation whose previous attempt recorded an error.
        if payload.get("error") is not None:
            continue
        task_id = str(payload["task_id"])
        trial_idx = _resolve_trace_trial_idx(trace_file, payload)
        normalized_payload = dict(payload)
        normalized_payload.setdefault("trial_idx", trial_idx)
        key = (task_id, trial_idx)
        records[key] = trace_payload_to_record(normalized_payload)
        traces[key] = normalized_payload

    return records, traces


def load_completed_task_traces(
    run_dir: Path,
) -> tuple[dict[str, TaskTraceRecord], dict[str, dict[str, Any]]]:
    """Load error-free completed single-trial task records and trace payloads."""
    trial_records, trial_traces = load_completed_trial_traces(run_dir)
    records: dict[str, TaskTraceRecord] = {}
    traces: dict[str, dict[str, Any]] = {}
    for (task_id, trial_idx), record in trial_records.items():
        if trial_idx == 0 or task_id not in records:
            records[task_id] = record
            traces[task_id] = trial_traces[(task_id, trial_idx)]
    return records, traces


def write_run_artifacts(
    output_root: Path,
    manifest: RunManifest,
    task_traces: Mapping[str, dict[str, Any]],
) -> Path:
    """Persist manifest.json and per-task trace JSONs under output_root/<run_id>/."""
    run_dir = output_root / manifest.run_id
    write_manifest(run_dir, manifest)
    for task_id, trace_payload in task_traces.items():
        write_task_trace(run_dir, task_id, trace_payload)
    return run_dir
