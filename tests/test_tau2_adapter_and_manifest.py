"""Offline tests for Tau2BaselineAgentAdapter and RunManifest artifact writer."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import MultiToolMessage, ToolMessage, UserMessage
from tau2.environment.tool import Tool

from agent_core.baseline_agent import BaselineBankingAgent
from agent_core.types import LLMResponse, TokenUsage, ToolCall
from eval_harness.budget import BudgetExceededError, BudgetGuard
from eval_harness.manifest import (
    RunManifest,
    TaskTraceRecord,
    ToolCallRecord,
    write_run_artifacts,
)
from eval_harness.tau2_adapter import (
    Tau2BaselineAgentAdapter,
    tau2_tool_to_spec,
)
from tests.test_baseline_agent import FakeLLMClient


def _kb_search_stub(query: str) -> str:
    """Search the knowledge base for policy documents.

    Args:
        query: Search query string.

    Returns:
        Matched policy text.
    """
    return f"Result for {query}"


def test_tau2_adapter_subclass_tool_conversion_and_half_duplex_rules() -> None:
    tau2_tool = Tool(_kb_search_stub)
    spec = tau2_tool_to_spec(tau2_tool)
    assert spec.name == "_kb_search_stub"
    assert "query" in spec.parameters["properties"]

    fake_llm = FakeLLMClient(
        [
            # Deliberately emit BOTH text and tool_calls to verify adapter normalizes for tau2.
            LLMResponse(
                content="Let me search the knowledge base.",
                tool_calls=(
                    ToolCall(id="call_1", name="_kb_search_stub", arguments={"query": "fee"}),
                ),
                usage=TokenUsage(
                    prompt_tokens=40,
                    completion_tokens=10,
                    total_tokens=50,
                    cost_usd=Decimal("0.000050"),
                ),
                latency_ms=10.0,
                model="fake-model",
            ),
            LLMResponse(
                content="Your checking account has no monthly fee.",
                tool_calls=(),
                usage=TokenUsage(
                    prompt_tokens=60,
                    completion_tokens=15,
                    total_tokens=75,
                    cost_usd=Decimal("0.000075"),
                ),
                latency_ms=11.0,
                model="fake-model",
            ),
        ]
    )

    baseline = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=[spec],
        domain_policy="Check policy before answering.",
        max_turns=5,
    )
    budget = BudgetGuard(
        max_run_cost_usd=Decimal("2.00"),
        project_cost_ceiling_usd=Decimal("20.00"),
    )
    adapter = Tau2BaselineAgentAdapter(
        tools=[tau2_tool],
        domain_policy="Check policy before answering.",
        baseline_agent=baseline,
        budget_guard=budget,
    )
    assert isinstance(adapter, HalfDuplexAgent)

    state = adapter.get_init_state()
    msg1, state = adapter.generate_next_message(
        UserMessage(role="user", content="Is there a monthly fee?"),
        state,
    )
    # Must pass tau2 half-duplex validate() (tool_calls only, content=None)
    msg1.validate()
    assert msg1.is_tool_call()
    assert msg1.content is None
    assert len(state.tool_calls) == 1

    # Feed MultiToolMessage back to adapter
    msg2, state = adapter.generate_next_message(
        MultiToolMessage(
            role="tool",
            tool_messages=[
                ToolMessage(
                    id="call_1", role="tool", content="No monthly fee.", requestor="assistant"
                )
            ],
        ),
        state,
    )
    msg2.validate()
    assert not msg2.is_tool_call()
    assert "no monthly fee" in (msg2.content or "").lower()
    assert budget.total_cost_usd == Decimal("0.000125")


def test_tau2_adapter_aborts_when_budget_exhausted() -> None:
    tau2_tool = Tool(_kb_search_stub)
    fake_llm = FakeLLMClient([])
    baseline = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=[tau2_tool_to_spec(tau2_tool)],
        domain_policy="Policy",
    )
    budget = BudgetGuard(
        max_run_cost_usd=Decimal("0.01"),
        project_cost_ceiling_usd=Decimal("20.00"),
    )
    budget.record_usage("user", prompt_tokens=10, completion_tokens=10, cost_usd=Decimal("0.01"))

    adapter = Tau2BaselineAgentAdapter(
        tools=[tau2_tool],
        domain_policy="Policy",
        baseline_agent=baseline,
        budget_guard=budget,
    )
    state = adapter.get_init_state()
    with pytest.raises(BudgetExceededError):
        adapter.generate_next_message(UserMessage(role="user", content="Hello"), state)


def test_write_run_artifacts_manifest_and_trace_schema(tmp_path: Path) -> None:
    manifest = RunManifest(
        schema_version="1.0",
        run_id="20261125T000000Z_smoke",
        created_at_utc="2026-11-25T00:00:00+00:00",
        git_commit="abc1234",
        tau2_version="1.0.1",
        tau2_commit="fc0055dc4e0a316c3f83133267fbd6faaa770992",
        domain="banking_knowledge",
        retrieval_config="bm25",
        split="smoke",
        seed=42,
        num_trials=1,
        agent_llm="openrouter/qwen/qwen3.7-flash",
        user_llm="openrouter/google/gemini-2.5-flash",
        max_turns=20,
        max_run_cost_usd=2.0,
        project_cost_ceiling_usd=20.0,
        task_ids=["task_034"],
        tasks_completed=1,
        tasks_passed=1,
        total_tokens=200,
        total_estimated_cost_usd=0.000125,
        budget_exceeded=False,
        results=[
            TaskTraceRecord(
                task_id="task_034",
                passed=True,
                reward=1.0,
                reward_breakdown={"DB": 1.0},
                termination_reason="user_stop",
                agent_turns=2,
                stopped_reason=None,
                tool_calls=[
                    ToolCallRecord(id="tc_1", name="KB_search", arguments={"query": "fee"}, turn=1)
                ],
                latency_ms=42.5,
                agent_prompt_tokens=100,
                agent_completion_tokens=25,
                user_prompt_tokens=50,
                user_completion_tokens=25,
                total_tokens=200,
                estimated_cost_usd=0.000125,
                error=None,
            )
        ],
    )
    run_dir = write_run_artifacts(
        tmp_path,
        manifest,
        {"task_034": {"task_id": "task_034", "passed": True, "messages": []}},
    )
    manifest_json = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    trace_json = json.loads((run_dir / "traces" / "task_034.json").read_text(encoding="utf-8"))

    for required_key in (
        "git_commit",
        "tau2_version",
        "tau2_commit",
        "agent_llm",
        "user_llm",
        "task_ids",
        "results",
        "total_tokens",
        "total_estimated_cost_usd",
    ):
        assert required_key in manifest_json
    assert manifest_json["results"][0]["tool_calls"][0]["name"] == "KB_search"
    assert trace_json["task_id"] == "task_034"
