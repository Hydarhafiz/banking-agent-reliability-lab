"""Structured JSON run manifest and atomic per-task trace writer."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any


def _quantize_usd(amount: Decimal) -> float:
    return float(amount.quantize(Decimal("0.000001")))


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
    user_llm_args: dict[str, Any] = field(default_factory=dict)
    tasks_scheduled: int = 0


def build_decimal_cost_float(amount: Decimal) -> float:
    """Convert an exact Decimal USD amount to a 6-decimal-place JSON float."""
    return _quantize_usd(amount)


def write_task_trace(
    run_dir: Path,
    task_id: str,
    trace_payload: Mapping[str, Any],
) -> Path:
    """Atomically write a single task trace JSON under run_dir/traces/<task_id>.json."""
    trace_path = run_dir / "traces" / f"{task_id}.json"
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

    tool_calls = [
        ToolCallRecord(
            id=str(tc.get("id", "")),
            name=str(tc.get("name", "")),
            arguments=dict(tc.get("arguments") or {}),
            turn=tc.get("turn"),
        )
        for tc in (trace_payload.get("tool_calls") or [])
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
        estimated_cost_usd=float(trace_payload.get("estimated_cost_usd", 0.0)),
        error=trace_payload.get("error"),
    )


def load_completed_task_traces(
    run_dir: Path,
) -> tuple[dict[str, TaskTraceRecord], dict[str, dict[str, Any]]]:
    """Load error-free completed task records and trace payloads from an existing run directory."""
    traces_dir = run_dir / "traces"
    records: dict[str, TaskTraceRecord] = {}
    traces: dict[str, dict[str, Any]] = {}
    if not traces_dir.is_dir():
        return records, traces

    for trace_file in sorted(traces_dir.glob("*.json")):
        try:
            payload = json.loads(trace_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "task_id" not in payload:
            continue
        # Retry any task whose previous attempt recorded an error.
        if payload.get("error") is not None:
            continue
        task_id = str(payload["task_id"])
        records[task_id] = trace_payload_to_record(payload)
        traces[task_id] = payload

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
