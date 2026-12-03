"""Export curated, sanitized M3 held-out trace pairs into data/demo_traces/."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_harness.diagnostics import (
    KB_DOC_ID_PATTERN,
    RETRIEVAL_TOOL_NAMES,
    analyze_task_trace,
)

DEFAULT_H0_DIR = Path("artifacts/runs/m3_held_out_h0_baseline")
DEFAULT_H2_DIR = Path("artifacts/runs/m3_held_out_h2_dense_guarded")
DEFAULT_TASKS_DIR = Path("vendor/tau2-bench/data/tau2/domains/banking_knowledge/tasks")
DEFAULT_OUTPUT_DIR = Path("data/demo_traces")

_MAX_TOOL_CONTENT_CHARS = 1800
_MAX_TEXT_CONTENT_CHARS = 3000

_ABS_PATH_PATTERN = re.compile(r"/(?:home|Users|var|tmp|opt|etc)/[^\s\"'<>]+")
_SECRET_PATTERN = re.compile(r"\b(?:sk-or-v1-[A-Za-z0-9_-]+|sk-[A-Za-z0-9]{16,})\b")

# Verified M3 headline metrics from docs/m3_held_out_evaluation.md.
M3_HEADLINE_KPIS: dict[str, Any] = {
    "pass_hat_1_lift_rel_pct": 40.0,
    "pass_hat_1_h0_pct": 12.50,
    "pass_hat_1_h2_pct": 17.50,
    "pass_hat_1_h0_raw": "15/120",
    "pass_hat_1_h2_raw": "21/120",
    "pass_hat_4_h0_raw": "1/30",
    "pass_hat_4_h2_raw": "2/30",
    "guardrail_recoveries_raw": "126/126",
    "guardrail_recovery_rate_pct": 100.0,
    "guardrail_false_blocks": 0,
    "leaked_errors_h0": "26/5",
    "leaked_errors_h2": "0/0",
    "cost_per_solved_h0_usd": "0.351652",
    "cost_per_solved_h2_usd": "0.182366",
    "cost_per_solved_reduction_pct": -48.1,
    "billed_cost_h0_usd": "5.274780",
    "billed_cost_h2_usd": "3.829694",
    "p50_latency_h0_s": 79.95,
    "p50_latency_h2_s": 111.49,
    "held_out_eval_runs": 240,
    "held_out_tasks": 30,
    "trials_per_task": 4,
}


@dataclass(frozen=True)
class CuratedScenarioSpec:
    """Selection metadata for one curated M3 H0-vs-H2 replay scenario."""

    scenario_id: str
    task_id: str
    trial_idx: int
    tag: str
    title: str
    customer_goal: str
    summary: str
    h0_passes_of_4: int
    h2_passes_of_4: int


CURATED_SCENARIOS: tuple[CuratedScenarioSpec, ...] = (
    CuratedScenarioSpec(
        scenario_id="task_015",
        task_id="task_015",
        trial_idx=0,
        tag="Retrieval Win",
        title="Referral Link Check — Semantic Search Finds the Right Rule",
        customer_goal=(
            "Customer asks for a referral link from an outdated mailed card promo; the agent "
            "must check active referral policies, explain which offers are valid, and issue "
            "the correct referral link tool."
        ),
        summary=(
            "Keyword search missed the Platinum Rewards referral rule in all 4 baseline runs "
            "(0/4). Upgraded semantic search located 100% of required policy documents and solved "
            "every trial (4/4) at lower API cost."
        ),
        h0_passes_of_4=0,
        h2_passes_of_4=4,
    ),
    CuratedScenarioSpec(
        scenario_id="task_089",
        task_id="task_089",
        trial_idx=2,
        tag="Guardrail Recovery",
        title="Multi-Step Debit Dispute — Safety Checks Catch Bad Time & Locked Tools",
        customer_goal=(
            "Customer needs identity verification and multi-step debit account actions; the agent "
            "must check the real clock before logging verification and unlock restricted backend "
            "tools before calling them."
        ),
        summary=(
            "Standard AI failed all 4 runs (0/4) on this multi-step debit card case. Upgraded AI "
            "blocked a guessed verification timestamp and two un-unlocked tool calls, guided "
            "the model to self-correct all 3 in-turn, and solved the ticket."
        ),
        h0_passes_of_4=0,
        h2_passes_of_4=2,
    ),
    CuratedScenarioSpec(
        scenario_id="task_064",
        task_id="task_064",
        trial_idx=2,
        tag="Loop Breaker",
        title="Complex Policy Lookup — Loop Cap Stops Costly Retries",
        customer_goal=(
            "Customer raises a multi-policy banking request that causes unguarded search loops; "
            "the agent must stop repeating searches and switch to account inspection tools to "
            "finish the workflow."
        ),
        summary=(
            "Standard AI spiraled into repeated policy searches and spent $0.1811 while still "
            "failing. Upgraded AI triggered consecutive_search_cap to break the loop, complete "
            "the account actions, and pass at $0.0263."
        ),
        h0_passes_of_4=0,
        h2_passes_of_4=1,
    ),
    CuratedScenarioSpec(
        scenario_id="task_080",
        task_id="task_080",
        trial_idx=1,
        tag="Honest Trade-Off",
        title="Multi-Card Workflow — Honest Trade-Off at Turn Limit",
        customer_goal=(
            "Customer needs a long multi-card review requiring many chained actions; shows how "
            "H2 recovers all safety checks and completes more steps (52.9% -> 79.4%) yet still "
            "hits the 40-turn cap."
        ),
        summary=(
            "Transparent failure case: Upgraded AI caught and fixed 5 tool-protocol mistakes, "
            "but checking multiple credit cards still hit the 40-turn limit before finishing."
        ),
        h0_passes_of_4=0,
        h2_passes_of_4=0,
    ),
    CuratedScenarioSpec(
        scenario_id="task_007",
        task_id="task_007",
        trial_idx=2,
        tag="Honest Trade-Off",
        title="Credit Card Recommendation — Honest Variance Without Guardrails",
        customer_goal=(
            "Customer asks for a credit card recommendation; shows a case where zero guardrails "
            "triggered and outcome shifted due to retrieval ranking and simulator phrasing "
            "variance."
        ),
        summary=(
            "Transparent regression case: zero safety guardrails fired in either version, yet "
            "search ranking differences caused Upgraded AI to recommend a different card "
            "(1/4 vs 3/4)."
        ),
        h0_passes_of_4=3,
        h2_passes_of_4=1,
    ),
)


def sanitize_text(value: str | None, *, max_chars: int = _MAX_TEXT_CONTENT_CHARS) -> str:
    """Redact local filesystem paths or secret patterns and bound long payloads."""
    if not value:
        return ""
    cleaned = _ABS_PATH_PATTERN.sub("[REDACTED_PATH]", value)
    cleaned = _SECRET_PATTERN.sub("[REDACTED_SECRET]", cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars]}\n... [truncated for compact replay]"


def _sanitize_arguments(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, Mapping):
        return {}
    sanitized: dict[str, Any] = {}
    for key, raw_val in arguments.items():
        if isinstance(raw_val, str):
            sanitized[str(key)] = sanitize_text(raw_val, max_chars=500)
        elif isinstance(raw_val, (int, float, bool)) or raw_val is None:
            sanitized[str(key)] = raw_val
        else:
            sanitized[str(key)] = sanitize_text(json.dumps(raw_val), max_chars=500)
    return sanitized


def _extract_retrieved_doc_ids_from_text(content: str) -> list[str]:
    seen: list[str] = []
    for match in KB_DOC_ID_PATTERN.finditer(content):
        doc_id = match.group(1)
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def _summarize_tool_response(tool_name: str, content: str, doc_ids: list[str]) -> str:
    if not content:
        return "Empty tool response"
    if content.lstrip().startswith("Error:"):
        first_line = content.strip().splitlines()[0]
        return sanitize_text(first_line, max_chars=220)
    if tool_name in RETRIEVAL_TOOL_NAMES:
        if doc_ids:
            return f"Retrieved {len(doc_ids)} doc(s): {', '.join(doc_ids[:4])}"
        return "No matching KB documents found"
    first_line = content.strip().splitlines()[0]
    return sanitize_text(first_line, max_chars=220)


def _sanitize_turns(trace: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_messages = trace.get("messages") or []
    tool_names_by_call_id: dict[str, str] = {}
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            continue
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, Mapping) and tc.get("id"):
                tool_names_by_call_id[str(tc["id"])] = str(tc.get("name") or "")

    turns: list[dict[str, Any]] = []
    for step_idx, msg in enumerate(raw_messages, start=1):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "unknown")
        raw_content = str(msg.get("content") or "")
        raw_tool_calls = msg.get("tool_calls") or []
        tool_calls: list[dict[str, Any]] = []
        for tc in raw_tool_calls:
            if not isinstance(tc, Mapping):
                continue
            tool_calls.append(
                {
                    "id": str(tc.get("id") or ""),
                    "name": str(tc.get("name") or ""),
                    "arguments": _sanitize_arguments(tc.get("arguments")),
                }
            )

        call_id = str(msg.get("id") or msg.get("tool_call_id") or "")
        tool_name = tool_names_by_call_id.get(call_id, str(msg.get("name") or ""))
        retrieved_doc_ids: list[str] = []
        tool_summary: str | None = None
        if role == "tool":
            if tool_name in RETRIEVAL_TOOL_NAMES:
                retrieved_doc_ids = _extract_retrieved_doc_ids_from_text(raw_content)
            tool_summary = _summarize_tool_response(tool_name, raw_content, retrieved_doc_ids)

        max_chars = _MAX_TOOL_CONTENT_CHARS if role == "tool" else _MAX_TEXT_CONTENT_CHARS
        turns.append(
            {
                "step_idx": step_idx,
                "turn_idx": msg.get("turn_idx"),
                "role": role,
                "tool_name": tool_name or None,
                "content": sanitize_text(raw_content, max_chars=max_chars),
                "tool_calls": tool_calls,
                "retrieved_doc_ids": retrieved_doc_ids,
                "tool_summary": tool_summary,
            }
        )
    return turns


def _build_arm_payload(
    *,
    arm_id: str,
    arm_label: str,
    retrieval_config: str,
    guardrails_enabled: bool,
    trace: Mapping[str, Any],
    required_documents: Sequence[str],
    expected_action_count: int,
    task_reward_basis: Sequence[str],
) -> dict[str, Any]:
    diag = analyze_task_trace(
        trace,
        required_documents=required_documents,
        expected_action_count=expected_action_count,
        task_reward_basis=task_reward_basis,
    )
    sanitized_guards = [
        {
            "turn": int(gt.get("turn", 0)),
            "guard_type": str(gt.get("guard_type") or ""),
            "tool_name": str(gt.get("tool_name") or ""),
            "detail": sanitize_text(str(gt.get("detail") or ""), max_chars=240),
            "recovered": bool(gt.get("recovered", False)),
        }
        for gt in (trace.get("guard_triggers") or [])
        if isinstance(gt, Mapping)
    ]

    return {
        "arm_id": arm_id,
        "arm_label": arm_label,
        "retrieval_config": retrieval_config,
        "guardrails_enabled": guardrails_enabled,
        "passed": diag.passed,
        "reward": diag.reward,
        "reward_basis": list(diag.reward_basis),
        "action_completion_pct": (
            round(diag.action_completion_rate * 100.0, 1)
            if diag.action_completion_rate is not None
            else None
        ),
        "doc_recall_pct": (
            round(diag.doc_recall * 100.0, 1) if diag.doc_recall is not None else None
        ),
        "required_doc_count": diag.required_doc_count,
        "retrieved_required_doc_count": diag.retrieved_required_doc_count,
        "guard_triggers_count": len(sanitized_guards),
        "guard_triggers_recovered": diag.signals.guard_triggers_recovered,
        "guard_triggers": sanitized_guards,
        "agent_turns": diag.agent_turns,
        "tool_call_count": diag.tool_call_count,
        "stopped_reason": trace.get("stopped_reason"),
        "latency_s": round(diag.latency_ms / 1000.0, 2),
        "actual_billed_cost_usd": f"{diag.actual_billed_cost_usd:.6f}",
        "total_tokens": diag.total_tokens,
        "turns": _sanitize_turns(trace),
    }


def export_demo_traces(
    *,
    h0_dir: Path = DEFAULT_H0_DIR,
    h2_dir: Path = DEFAULT_H2_DIR,
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    scenarios: Sequence[CuratedScenarioSpec] = CURATED_SCENARIOS,
) -> Path:
    """Export sanitized paired M3 H0/H2 scenario traces and manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_scenarios: list[dict[str, Any]] = []

    for spec in scenarios:
        task_path = tasks_dir / f"{spec.task_id}.json"
        task_raw = json.loads(task_path.read_text(encoding="utf-8"))
        required_docs = [str(d) for d in (task_raw.get("required_documents") or [])]
        eval_criteria = task_raw.get("evaluation_criteria") or {}
        expected_actions = len(eval_criteria.get("actions") or [])
        reward_basis = [str(x) for x in (eval_criteria.get("reward_basis") or [])]

        h0_trace_path = h0_dir / "traces" / f"{spec.task_id}__trial_{spec.trial_idx}.json"
        h2_trace_path = h2_dir / "traces" / f"{spec.task_id}__trial_{spec.trial_idx}.json"
        h0_trace = json.loads(h0_trace_path.read_text(encoding="utf-8"))
        h2_trace = json.loads(h2_trace_path.read_text(encoding="utf-8"))

        h0_arm = _build_arm_payload(
            arm_id="h0",
            arm_label="Baseline H0 (BM25, Unguarded)",
            retrieval_config="bm25",
            guardrails_enabled=False,
            trace=h0_trace,
            required_documents=required_docs,
            expected_action_count=expected_actions,
            task_reward_basis=reward_basis,
        )
        h2_arm = _build_arm_payload(
            arm_id="h2",
            arm_label="Candidate H2 (Dense + Guardrails)",
            retrieval_config="qwen_embeddings",
            guardrails_enabled=True,
            trace=h2_trace,
            required_documents=required_docs,
            expected_action_count=expected_actions,
            task_reward_basis=reward_basis,
        )

        scenario_filename = f"{spec.scenario_id}.json"
        scenario_payload = {
            "schema_version": "1.0",
            "scenario_id": spec.scenario_id,
            "task_id": spec.task_id,
            "trial_idx": spec.trial_idx,
            "tag": spec.tag,
            "title": spec.title,
            "customer_goal": spec.customer_goal,
            "summary": spec.summary,
            "aggregate_task_record": {
                "h0_passes_of_4": spec.h0_passes_of_4,
                "h2_passes_of_4": spec.h2_passes_of_4,
                "reward_basis": reward_basis,
            },
            "arms": {
                "h0": h0_arm,
                "h2": h2_arm,
            },
        }
        (output_dir / scenario_filename).write_text(
            json.dumps(scenario_payload, indent=2) + "\n",
            encoding="utf-8",
        )

        manifest_scenarios.append(
            {
                "scenario_id": spec.scenario_id,
                "task_id": spec.task_id,
                "trial_idx": spec.trial_idx,
                "file": scenario_filename,
                "tag": spec.tag,
                "title": spec.title,
                "customer_goal": spec.customer_goal,
                "summary": spec.summary,
                "h0_passes_of_4": spec.h0_passes_of_4,
                "h2_passes_of_4": spec.h2_passes_of_4,
                "h0_summary": {
                    "passed": h0_arm["passed"],
                    "action_completion_pct": h0_arm["action_completion_pct"],
                    "doc_recall_pct": h0_arm["doc_recall_pct"],
                    "guard_triggers_count": h0_arm["guard_triggers_count"],
                    "latency_s": h0_arm["latency_s"],
                    "actual_billed_cost_usd": h0_arm["actual_billed_cost_usd"],
                },
                "h2_summary": {
                    "passed": h2_arm["passed"],
                    "action_completion_pct": h2_arm["action_completion_pct"],
                    "doc_recall_pct": h2_arm["doc_recall_pct"],
                    "guard_triggers_count": h2_arm["guard_triggers_count"],
                    "latency_s": h2_arm["latency_s"],
                    "actual_billed_cost_usd": h2_arm["actual_billed_cost_usd"],
                },
            }
        )

    manifest_payload = {
        "schema_version": "1.0",
        "project": "banking-agent-reliability-lab",
        "evaluation_scope": {
            "split": "held_out",
            "total_tasks": 30,
            "trials_per_task": 4,
            "total_simulations": 240,
            "agent_model": "openrouter/anthropic/claude-haiku-5.5",
            "agent_reasoning_effort": "low",
            "user_simulator": "openrouter/openai/gpt-4.1-mini",
            "agent_core_git_sha": "d5a87ac4123ca7dabf73c2069d636ea63145ff92",
            "disclaimer": (
                "Controlled internal comparison on a stratified 30-task held_out subset of "
                "tau2-bench v1.0.1 (banking_knowledge domain, 97 total tasks). Not an official "
                "full-benchmark leaderboard score."
            ),
        },
        "headline_kpis": M3_HEADLINE_KPIS,
        "scenarios": manifest_scenarios,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sanitized M3 trace replay bundle.")
    parser.add_argument("--h0-dir", type=Path, default=DEFAULT_H0_DIR)
    parser.add_argument("--h2-dir", type=Path, default=DEFAULT_H2_DIR)
    parser.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    manifest_path = export_demo_traces(
        h0_dir=args.h0_dir,
        h2_dir=args.h2_dir,
        tasks_dir=args.tasks_dir,
        output_dir=args.output_dir,
    )
    print(f"Exported sanitized M3 demo traces -> {manifest_path}")


if __name__ == "__main__":
    main()
