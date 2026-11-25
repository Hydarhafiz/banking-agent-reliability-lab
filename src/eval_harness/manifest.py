"""Structured JSON run manifest and per-task trace writer."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any


def _quantize_usd(amount: Decimal) -> float:
    return float(amount.quantize(Decimal("0.000001")))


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


def build_decimal_cost_float(amount: Decimal) -> float:
    """Convert an exact Decimal USD amount to a 6-decimal-place JSON float."""
    return _quantize_usd(amount)


def write_run_artifacts(
    output_root: Path,
    manifest: RunManifest,
    task_traces: Mapping[str, dict[str, Any]],
) -> Path:
    """Persist manifest.json and per-task trace JSONs under output_root/<run_id>/."""
    run_dir = output_root / manifest.run_id
    traces_dir = run_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(asdict(manifest), indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    for task_id, trace_payload in task_traces.items():
        trace_path = traces_dir / f"{task_id}.json"
        trace_path.write_text(
            json.dumps(trace_payload, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    return run_dir
