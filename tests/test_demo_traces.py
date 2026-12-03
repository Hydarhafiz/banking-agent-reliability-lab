"""Offline contract tests for curated sanitized M3 demo trace replay bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path

DEMO_TRACES_DIR = Path("data/demo_traces")
FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"/(?:home|Users)/"),
    re.compile(r"sk-or-v1-"),
    re.compile(r"OPENROUTER_API_KEY"),
    re.compile(r"SANDBOX_ACCESS_CODE"),
)


def test_demo_traces_manifest_and_kpis_present() -> None:
    manifest_path = DEMO_TRACES_DIR / "manifest.json"
    assert manifest_path.is_file(), "Expected committed data/demo_traces/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    kpis = manifest["headline_kpis"]
    assert kpis["pass_hat_1_lift_rel_pct"] == 40.0
    assert kpis["guardrail_recoveries_raw"] == "126/126"
    assert kpis["guardrail_false_blocks"] == 0
    assert kpis["cost_per_solved_reduction_pct"] == -48.1
    assert kpis["held_out_eval_runs"] == 240

    scenarios = manifest["scenarios"]
    assert len(scenarios) == 5
    ids = [s["scenario_id"] for s in scenarios]
    assert ids == ["task_015", "task_089", "task_064", "task_080", "task_007"]
    assert all(isinstance(s.get("customer_goal"), str) and s["customer_goal"] for s in scenarios)


def test_demo_trace_files_have_paired_arms_and_no_leaked_paths_or_secrets() -> None:
    manifest = json.loads((DEMO_TRACES_DIR / "manifest.json").read_text(encoding="utf-8"))

    for entry in manifest["scenarios"]:
        scenario_path = DEMO_TRACES_DIR / entry["file"]
        assert scenario_path.is_file(), f"Missing scenario JSON: {scenario_path}"
        raw_text = scenario_path.read_text(encoding="utf-8")
        for pattern in FORBIDDEN_TEXT_PATTERNS:
            assert not pattern.search(raw_text), (
                f"Forbidden pattern {pattern.pattern} in {entry['file']}"
            )

        payload = json.loads(raw_text)
        arms = payload["arms"]
        assert set(arms.keys()) == {"h0", "h2"}
        for arm_id in ("h0", "h2"):
            arm = arms[arm_id]
            assert arm["turns"], f"Expected non-empty turns in {entry['file']} {arm_id}"
            for turn in arm["turns"]:
                assert "role" in turn
                assert "content" in turn
                assert "tool_calls" in turn
                assert "retrieved_doc_ids" in turn

    # Verify specific M3 showcases are faithfully preserved
    task_015 = json.loads((DEMO_TRACES_DIR / "task_015.json").read_text(encoding="utf-8"))
    assert task_015["arms"]["h0"]["passed"] is False
    assert task_015["arms"]["h2"]["passed"] is True
    assert task_015["arms"]["h2"]["doc_recall_pct"] == 100.0

    task_089 = json.loads((DEMO_TRACES_DIR / "task_089.json").read_text(encoding="utf-8"))
    h2_89_types = {g["guard_type"] for g in task_089["arms"]["h2"]["guard_triggers"]}
    assert "ungrounded_timestamp" in h2_89_types
    assert "un_unlocked_discoverable_tool" in h2_89_types

    task_064 = json.loads((DEMO_TRACES_DIR / "task_064.json").read_text(encoding="utf-8"))
    h2_64_types = {g["guard_type"] for g in task_064["arms"]["h2"]["guard_triggers"]}
    assert "consecutive_search_cap" in h2_64_types
