"""Offline tests for BaselineBankingAgent state tracking, tool calls, and turn bounds."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

import pytest

from agent_core.baseline_agent import BaselineBankingAgent
from agent_core.litellm_client import LiteLLMClient, compute_token_cost_usd
from agent_core.types import (
    AgentMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolSpec,
)


class FakeLLMClient:
    """Deterministic scripted LLMClient fake for offline agent tests."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[AgentMessage], list[ToolSpec]]] = []

    def complete(
        self,
        messages: list[AgentMessage],
        tools: list[ToolSpec],
    ) -> LLMResponse:
        self.calls.append((list(messages), list(tools)))
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return self._responses.pop(0)


def _sample_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="KB_search",
            description="Search the banking knowledge base with BM25.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    ]


def test_baseline_agent_conversation_tool_dispatch_and_multitool() -> None:
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="tc_1", name="KB_search", arguments={"query": "wire fee"}),
                    ToolCall(id="tc_2", name="KB_search", arguments={"query": "checking tier"}),
                ),
                usage=TokenUsage(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                    cost_usd=Decimal("0.000100"),
                ),
                latency_ms=12.5,
                model="fake-model",
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="Standard wire transfers carry a $25 fee.",
                tool_calls=(),
                usage=TokenUsage(
                    prompt_tokens=150,
                    completion_tokens=30,
                    total_tokens=180,
                    cost_usd=Decimal("0.000150"),
                ),
                latency_ms=15.0,
                model="fake-model",
                finish_reason="stop",
            ),
        ]
    )
    agent = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=_sample_tools(),
        domain_policy="Always verify policy with KB_search.",
        max_turns=5,
    )
    state = agent.init_state()

    reply1, state = agent.step(
        AgentMessage(role="user", content="What is the wire transfer fee?"),
        state,
    )
    assert reply1.is_tool_call
    assert len(reply1.tool_calls) == 2
    assert state.turn_count == 1
    assert len(state.tool_calls_made) == 2

    reply2, state = agent.step(
        [
            AgentMessage(role="tool", tool_call_id="tc_1", content="Wire fee is $25."),
            AgentMessage(role="tool", tool_call_id="tc_2", content="Checking tier info."),
        ],
        state,
    )
    assert not reply2.is_tool_call
    assert "$25" in (reply2.content or "")
    assert state.turn_count == 2
    assert state.total_prompt_tokens == 250
    assert state.total_completion_tokens == 50
    assert state.total_cost_usd == Decimal("0.000250")
    assert state.stopped_reason is None


def test_baseline_agent_enforces_max_turns_without_calling_llm() -> None:
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content="Turn 1 reply",
                tool_calls=(),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content="Turn 2 reply",
                tool_calls=(),
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                latency_ms=5.0,
                model="fake-model",
            ),
        ]
    )
    agent = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=_sample_tools(),
        domain_policy="Policy",
        max_turns=2,
    )
    state = agent.init_state()

    _, state = agent.step(AgentMessage(role="user", content="Hi"), state)
    _, state = agent.step(AgentMessage(role="user", content="Next"), state)
    assert state.turn_count == 2
    assert len(fake_llm.calls) == 2

    bounded_msg, state = agent.step(AgentMessage(role="user", content="One more"), state)
    assert state.turn_count == 2
    assert len(fake_llm.calls) == 2
    assert state.stopped_reason == "max_turns_reached"
    assert "maximum turn limit" in (bounded_msg.content or "").lower()


def test_litellm_client_rejects_openrouter_auto_and_computes_decimal_cost() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        LiteLLMClient("openrouter/auto")

    cost = compute_token_cost_usd(
        prompt_tokens=2000,
        completion_tokens=500,
        prompt_price_per_1m=Decimal("0.05"),
        completion_price_per_1m=Decimal("0.20"),
    )
    assert cost == Decimal("0.000200")
