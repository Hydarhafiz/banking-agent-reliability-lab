"""Offline tests for BaselineBankingAgent state tracking, tool calls, and turn bounds."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent_core.baseline_agent import BaselineBankingAgent, build_system_prompt
from agent_core.litellm_client import LiteLLMClient, compute_token_cost_usd, extract_usage_metrics
from agent_core.types import (
    AgentFeatureConfig,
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


def test_extract_usage_metrics_parses_openrouter_cost_and_cache_with_fallback() -> None:
    response_with_openrouter_usage = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=10000,
            completion_tokens=200,
            total_tokens=10200,
            cost=0.000185,
            prompt_tokens_details=SimpleNamespace(cached_tokens=8000),
        )
    )
    usage = extract_usage_metrics(
        response_with_openrouter_usage,
        prompt_price_per_1m=Decimal("0.05"),
        completion_price_per_1m=Decimal("0.20"),
    )
    assert usage.cached_tokens == 8000
    assert usage.actual_billed_cost_usd == Decimal("0.000185")
    assert usage.cost_usd == Decimal("0.000185")
    assert usage.uncached_estimated_cost_usd == Decimal("0.000540")

    response_without_cost = SimpleNamespace(
        usage={
            "prompt_tokens": 10000,
            "completion_tokens": 200,
            "total_tokens": 10200,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        _hidden_params={},
    )
    fallback_usage = extract_usage_metrics(
        response_without_cost,
        prompt_price_per_1m=Decimal("0.05"),
        completion_price_per_1m=Decimal("0.20"),
    )
    assert fallback_usage.actual_billed_cost_usd is None
    assert fallback_usage.uncached_estimated_cost_usd == Decimal("0.000540")
    assert fallback_usage.cost_usd == Decimal("0.000540")


def _protocol_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="KB_search",
            description="Search KB",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            mutates_state=False,
        ),
        ToolSpec(
            name="grep",
            description="Regex search KB",
            parameters={"type": "object", "properties": {"pattern": {"type": "string"}}},
            mutates_state=False,
        ),
        ToolSpec(
            name="get_record",
            description="Read live record",
            parameters={"type": "object", "properties": {"id": {"type": "string"}}},
            mutates_state=False,
        ),
        ToolSpec(
            name="unlock_discoverable_agent_tool",
            description="Unlock a discoverable tool",
            parameters={
                "type": "object",
                "properties": {"agent_tool_name": {"type": "string"}},
            },
            mutates_state=True,
        ),
        ToolSpec(
            name="call_discoverable_agent_tool",
            description="Call an unlocked discoverable tool",
            parameters={
                "type": "object",
                "properties": {
                    "agent_tool_name": {"type": "string"},
                    "arguments": {"type": "string"},
                },
            },
            mutates_state=True,
        ),
        ToolSpec(
            name="write_action",
            description="Execute a state-changing action",
            parameters={"type": "object", "properties": {"id": {"type": "string"}}},
            mutates_state=True,
        ),
    ]


def test_b0_unchanged_prompt_and_pass_through_vs_b1_grounding() -> None:
    b0_prompt = build_system_prompt("Follow policy.", features=AgentFeatureConfig())
    default_prompt = build_system_prompt("Follow policy.")
    assert b0_prompt == default_prompt
    assert "unlock_discoverable_agent_tool" not in b0_prompt

    b1_features = AgentFeatureConfig(tool_protocol_grounding=True)
    b1_prompt = build_system_prompt("Follow policy.", features=b1_features)
    assert "unlock_discoverable_agent_tool" in b1_prompt
    assert "Never call a tool mentioned inside a knowledge document" in b1_prompt
    assert "special_support_codes" not in b1_prompt


def test_b1_unknown_tool_un_unlocked_and_duplicate_mutating_guards() -> None:
    b1 = AgentFeatureConfig(
        tool_protocol_grounding=True,
        unknown_tool_recovery=True,
        un_unlocked_tool_guard=True,
        duplicate_mutating_guard=True,
    )
    fake_llm = FakeLLMClient(
        [
            # Turn 1: direct call to unknown/discoverable tool -> intercepted internally
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="tc_1", name="hidden_tool_9999", arguments={"x": 1}),),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 2: calls call_discoverable_agent_tool before unlocking -> intercepted internally
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="tc_2",
                        name="call_discoverable_agent_tool",
                        arguments={"agent_tool_name": "hidden_tool_9999", "arguments": "{}"},
                    ),
                ),
                usage=TokenUsage(prompt_tokens=120, completion_tokens=10, total_tokens=130),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 3: unlocks hidden_tool_9999 -> allowed and sent out
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="tc_3",
                        name="unlock_discoverable_agent_tool",
                        arguments={"agent_tool_name": "hidden_tool_9999"},
                    ),
                ),
                usage=TokenUsage(prompt_tokens=140, completion_tokens=10, total_tokens=150),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 4: calls unlocked tool -> allowed and sent out
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="tc_4",
                        name="call_discoverable_agent_tool",
                        arguments={
                            "agent_tool_name": "hidden_tool_9999",
                            "arguments": '{"b": 2, "a": 1}',
                        },
                    ),
                ),
                usage=TokenUsage(prompt_tokens=160, completion_tokens=10, total_tokens=170),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 5: identical duplicate mutating call (different JSON whitespace/order) -> blocked
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="tc_5",
                        name="call_discoverable_agent_tool",
                        arguments={
                            "agent_tool_name": "hidden_tool_9999",
                            "arguments": '{"a":1,"b":2}',
                        },
                    ),
                ),
                usage=TokenUsage(prompt_tokens=180, completion_tokens=10, total_tokens=190),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 6: recovers cleanly with text response
            LLMResponse(
                content="Done!",
                tool_calls=(),
                usage=TokenUsage(prompt_tokens=200, completion_tokens=10, total_tokens=210),
                latency_ms=5.0,
                model="fake-model",
            ),
        ]
    )
    agent = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=_protocol_tools(),
        domain_policy="Policy",
        max_turns=10,
        features=b1,
    )
    state = agent.init_state()

    # Turns 1 & 2 blocked internally; Turn 3 (unlock) returns to caller
    reply, state = agent.step(AgentMessage(role="user", content="Help me"), state)
    assert [tc.name for tc in reply.tool_calls] == ["unlock_discoverable_agent_tool"]
    assert state.turn_count == 3
    assert [gt.guard_type for gt in state.guard_triggers] == [
        "direct_unknown_tool",
        "un_unlocked_discoverable_tool",
    ]
    assert state.guard_triggers[0].recovered is False  # next turn hit un_unlocked
    assert state.guard_triggers[1].recovered is True  # turn 3 succeeded

    # Unlock succeeds -> turn 4 calls discoverable tool cleanly
    reply, state = agent.step(
        AgentMessage(role="tool", tool_call_id="tc_3", content="Tool unlocked: hidden_tool_9999"),
        state,
    )
    assert [tc.name for tc in reply.tool_calls] == ["call_discoverable_agent_tool"]
    assert "hidden_tool_9999" in state.unlocked_discoverable_tools

    # Tool result arrives -> turn 5 tries duplicate mutating call -> blocked -> turn 6 finishes
    reply, state = agent.step(
        AgentMessage(role="tool", tool_call_id="tc_4", content="Action succeeded"),
        state,
    )
    assert reply.content == "Done!"
    assert len(state.guard_triggers) == 3
    assert state.guard_triggers[2].guard_type == "duplicate_mutating_call"
    assert state.guard_triggers[2].recovered is True


def test_b2_duplicate_search_blocker_and_consecutive_search_cap() -> None:
    b2 = AgentFeatureConfig(
        duplicate_search_blocker=True,
        consecutive_search_cap=4,
    )
    fake_llm = FakeLLMClient(
        [
            # Turn 1: search 1
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s1", name="KB_search", arguments={"query": "wire fee"}),),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 2: reordered duplicate search -> blocked, then Turn 3: distinct search 2
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s2", name="KB_search", arguments={"query": "Fee   Wire!"}),
                ),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s3", name="KB_search", arguments={"query": "atm limit"}),),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 4: search 3
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s4", name="grep", arguments={"pattern": "overdraft"}),),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 5: search 4 (reaches cap=4)
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s5", name="KB_search", arguments={"query": "routing number"}),
                ),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 6: 5th consecutive search-only turn -> blocked by cap=4 -> Turn 7 reads record
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s6", name="KB_search", arguments={"query": "closing fee"}),
                ),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="r1", name="get_record", arguments={"id": "u1"}),),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                latency_ms=5.0,
                model="fake-model",
            ),
        ]
    )
    agent = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=_protocol_tools(),
        domain_policy="Policy",
        max_turns=15,
        features=b2,
    )
    state = agent.init_state()

    reply, state = agent.step(AgentMessage(role="user", content="Question"), state)
    assert reply.tool_calls[0].id == "s1"
    assert state.consecutive_search_turns == 1

    # s2 blocked as duplicate_search; s3 succeeds
    reply, state = agent.step(
        AgentMessage(role="tool", tool_call_id="s1", content="Doc 1"),
        state,
    )
    assert reply.tool_calls[0].id == "s3"
    assert state.consecutive_search_turns == 2
    assert state.guard_triggers[0].guard_type == "duplicate_search"
    assert state.guard_triggers[0].recovered is True

    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s3", content="Doc 2"), state)
    assert reply.tool_calls[0].id == "s4"
    assert state.consecutive_search_turns == 3

    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s4", content="Doc 3"), state)
    assert reply.tool_calls[0].id == "s5"
    assert state.consecutive_search_turns == 4

    # s6 blocked by consecutive_search_cap=4; r1 allowed and resets consecutive_search_turns=0
    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s5", content="Doc 4"), state)
    assert reply.tool_calls[0].id == "r1"
    assert state.consecutive_search_turns == 0
    assert state.guard_triggers[1].guard_type == "consecutive_search_cap"
    assert state.guard_triggers[1].recovered is True


def test_b2_search_cap_backoff_non_search_hint_and_unconditional_duplicate_block() -> None:
    b5 = AgentFeatureConfig(
        tool_protocol_grounding=False,
        unknown_tool_recovery=True,
        un_unlocked_tool_guard=True,
        duplicate_mutating_guard=True,
        duplicate_search_blocker=True,
        consecutive_search_cap=4,
        search_cap_backoff_blocks=2,
    )
    fake_llm = FakeLLMClient(
        [
            # Turns 1-4: 4 distinct searches fill cap=4
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s1", name="KB_search", arguments={"query": "wire fee"}),),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s2", name="KB_search", arguments={"query": "atm fee"}),),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s3", name="grep", arguments={"pattern": "tier"}),),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s4", name="KB_search", arguments={"query": "routing code"}),
                ),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 5: 1st cap block (fresh query) -> lists non-search tools
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s5", name="KB_search", arguments={"query": "monthly fee"}),
                ),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 6: 2nd consecutive cap block (fresh query)
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="s6", name="KB_search", arguments={"query": "card fee"}),),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 7: duplicate query ("Fee Wire") must STILL be blocked unconditionally
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s_dup", name="KB_search", arguments={"query": "Fee Wire"}),
                ),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 8: brand-new non-duplicate query allowed via backoff (1 fresh search)
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s7", name="KB_search", arguments={"query": "wire limit"}),
                ),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 9: cap re-armed -> next fresh search blocked again
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(id="s8", name="KB_search", arguments={"query": "foreign fee"}),
                ),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
            # Turn 10: agent finally calls a non-search tool, resetting search counters
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="r1", name="get_record", arguments={"id": "u1"}),),
                usage=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                latency_ms=5.0,
                model="fake-model",
            ),
        ]
    )
    agent = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=_protocol_tools(),
        domain_policy="Policy",
        max_turns=15,
        features=b5,
    )
    state = agent.init_state()

    reply, state = agent.step(AgentMessage(role="user", content="Help"), state)
    assert reply.tool_calls[0].id == "s1"
    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s1", content="Doc 1"), state)
    assert reply.tool_calls[0].id == "s2"
    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s2", content="Doc 2"), state)
    assert reply.tool_calls[0].id == "s3"
    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s3", content="Doc 3"), state)
    assert reply.tool_calls[0].id == "s4"

    # After s4: s5 (cap #1), s6 (cap #2), s_dup (duplicate_search), then s7 (backoff allowed!)
    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s4", content="Doc 4"), state)
    assert [tc.id for tc in reply.tool_calls] == ["s7"]
    assert state.consecutive_search_cap_blocks == 0
    assert state.consecutive_search_turns == 5
    assert [gt.guard_type for gt in state.guard_triggers] == [
        "consecutive_search_cap",
        "consecutive_search_cap",
        "duplicate_search",
    ]
    # Verify non-search tools from active schema are listed in the cap recovery message
    cap_tool_msgs = [
        m for m in state.messages if m.role == "tool" and m.tool_call_id in {"s5", "s6"}
    ]
    assert len(cap_tool_msgs) == 2
    for cap_msg in cap_tool_msgs:
        content = cap_msg.content or ""
        assert "Available non-search tools:" in content
        assert "get_record" in content
        assert "write_action" in content
        assert "KB_search" not in content.split("Available non-search tools:")[1].split(".")[0]

    # After s7 executes: s8 hits re-armed cap, then r1 executes and resets counters
    reply, state = agent.step(AgentMessage(role="tool", tool_call_id="s7", content="Doc 7"), state)
    assert [tc.id for tc in reply.tool_calls] == ["r1"]
    assert state.guard_triggers[-1].guard_type == "consecutive_search_cap"
    assert state.consecutive_search_turns == 0
    assert state.consecutive_search_cap_blocks == 0


def test_python_only_tool_guards_work_independently_from_prompt_grounding() -> None:
    python_only = AgentFeatureConfig(
        tool_protocol_grounding=False,
        unknown_tool_recovery=True,
        un_unlocked_tool_guard=True,
        duplicate_mutating_guard=True,
    )
    assert build_system_prompt("Policy.", features=python_only) == build_system_prompt(
        "Policy.", features=AgentFeatureConfig()
    )
    assert python_only.has_any_guardrail is True

    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content=None,
                tool_calls=(ToolCall(id="tc_1", name="secret_tool_1234", arguments={}),),
                usage=TokenUsage(prompt_tokens=40, completion_tokens=10, total_tokens=50),
                latency_ms=5.0,
                model="fake-model",
            ),
            LLMResponse(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="tc_2",
                        name="unlock_discoverable_agent_tool",
                        arguments={"agent_tool_name": "secret_tool_1234"},
                    ),
                ),
                usage=TokenUsage(prompt_tokens=60, completion_tokens=10, total_tokens=70),
                latency_ms=5.0,
                model="fake-model",
            ),
        ]
    )
    agent = BaselineBankingAgent(
        llm_client=fake_llm,
        tools=_protocol_tools(),
        domain_policy="Policy.",
        max_turns=5,
        features=python_only,
    )
    state = agent.init_state()
    reply, state = agent.step(AgentMessage(role="user", content="Run tool"), state)
    assert [tc.name for tc in reply.tool_calls] == ["unlock_discoverable_agent_tool"]
    assert [gt.guard_type for gt in state.guard_triggers] == ["direct_unknown_tool"]
    assert state.guard_triggers[0].recovered is True
