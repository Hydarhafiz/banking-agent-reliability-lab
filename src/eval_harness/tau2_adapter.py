"""Thin HalfDuplexAgent adapter connecting BaselineBankingAgent to tau2-bench v1.0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.message import (
    ToolCall as Tau2ToolCall,
)
from tau2.environment.tool import Tool

from agent_core.baseline_agent import BaselineBankingAgent
from agent_core.types import AgentMessage, AgentState, ToolCall, ToolSpec
from eval_harness.budget import BudgetGuard


@dataclass
class AdapterState:
    """Conversation state maintained by Tau2BaselineAgentAdapter across turns."""

    agent_state: AgentState
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def tau2_tool_to_spec(tool: Tool) -> ToolSpec:
    """Convert a tau2 Tool into a provider-agnostic ToolSpec."""
    schema = tool.openai_schema
    fn = schema["function"]
    underlying_func = getattr(tool, "_func", None)
    raw_mutates = getattr(underlying_func, "__mutates_state__", None)
    mutates_state = bool(raw_mutates) if raw_mutates is not None else None
    return ToolSpec(
        name=str(fn["name"]),
        description=str(fn.get("description") or fn["name"]),
        parameters=dict(fn.get("parameters") or {"type": "object", "properties": {}}),
        mutates_state=mutates_state,
    )


def tau2_message_to_agent_messages(message: ValidAgentInputMessage) -> list[AgentMessage]:
    """Convert a tau2 UserMessage, ToolMessage, or MultiToolMessage to AgentMessages."""
    if isinstance(message, MultiToolMessage):
        return [
            AgentMessage(
                role="tool",
                content=tm.content,
                tool_call_id=tm.id,
            )
            for tm in message.tool_messages
        ]
    if isinstance(message, ToolMessage):
        return [
            AgentMessage(
                role="tool",
                content=message.content,
                tool_call_id=message.id,
            )
        ]
    if isinstance(message, UserMessage):
        return [AgentMessage(role="user", content=message.content)]
    raise TypeError(f"Unsupported tau2 input message type: {type(message).__name__}")


def _history_message_to_agent_message(message: Message) -> AgentMessage:
    if isinstance(message, UserMessage):
        return AgentMessage(role="user", content=message.content)
    if isinstance(message, ToolMessage):
        return AgentMessage(
            role="tool",
            content=message.content,
            tool_call_id=message.id,
        )
    if isinstance(message, AssistantMessage):
        tool_calls = tuple(
            ToolCall(id=tc.id, name=tc.name, arguments=dict(tc.arguments))
            for tc in (message.tool_calls or [])
        )
        return AgentMessage(
            role="assistant",
            content=message.content,
            tool_calls=tool_calls,
        )
    raise TypeError(f"Unsupported tau2 history message type: {type(message).__name__}")


def agent_message_to_tau2_assistant(
    message: AgentMessage,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: Decimal,
    latency_ms: float,
) -> AssistantMessage:
    """Convert an AgentMessage to tau2's half-duplex AssistantMessage."""
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if message.tool_calls:
        tau2_calls = [
            Tau2ToolCall(
                id=tc.id,
                name=tc.name,
                arguments=dict(tc.arguments),
                requestor="assistant",
            )
            for tc in message.tool_calls
        ]
        # Half-duplex tau2 validation rejects messages containing both text and tool calls.
        return AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=tau2_calls,
            cost=float(cost_usd),
            usage=usage,
            generation_time_seconds=latency_ms / 1000.0,
        )

    return AssistantMessage(
        role="assistant",
        content=message.content,
        tool_calls=None,
        cost=float(cost_usd),
        usage=usage,
        generation_time_seconds=latency_ms / 1000.0,
    )


class Tau2BaselineAgentAdapter(HalfDuplexAgent[AdapterState]):
    """HalfDuplexAgent adapter delegating reasoning to BaselineBankingAgent."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        baseline_agent: BaselineBankingAgent,
        budget_guard: BudgetGuard,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.baseline_agent = baseline_agent
        self.budget_guard = budget_guard
        self.seed: int | None = None

    def set_seed(self, seed: int) -> None:
        """Record seed supplied by tau2 Orchestrator."""
        self.seed = seed

    def get_init_state(
        self,
        message_history: list[Message] | None = None,
    ) -> AdapterState:
        """Initialize agent state from optional prior tau2 conversation history."""
        prior = [_history_message_to_agent_message(m) for m in (message_history or [])]
        agent_state = self.baseline_agent.init_state(initial_messages=prior)
        return AdapterState(agent_state=agent_state)

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: AdapterState,
    ) -> tuple[AssistantMessage, AdapterState]:
        """Enforce budget guard, invoke BaselineBankingAgent, and translate response."""
        self.budget_guard.check_budget()

        prev_prompt = state.agent_state.total_prompt_tokens
        prev_completion = state.agent_state.total_completion_tokens
        prev_cost = state.agent_state.total_cost_usd
        prev_latency = state.agent_state.total_latency_ms

        incoming = tau2_message_to_agent_messages(message)
        assistant_msg, updated_agent_state = self.baseline_agent.step(
            incoming,
            state.agent_state,
        )
        state.agent_state = updated_agent_state

        turn_prompt = updated_agent_state.total_prompt_tokens - prev_prompt
        turn_completion = updated_agent_state.total_completion_tokens - prev_completion
        turn_cost = updated_agent_state.total_cost_usd - prev_cost
        turn_latency = updated_agent_state.total_latency_ms - prev_latency

        if assistant_msg.tool_calls:
            for tc in assistant_msg.tool_calls:
                state.tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": dict(tc.arguments),
                        "turn": updated_agent_state.turn_count,
                    }
                )

        if turn_prompt > 0 or turn_completion > 0 or turn_cost > Decimal("0"):
            self.budget_guard.record_usage(
                source="agent",
                prompt_tokens=turn_prompt,
                completion_tokens=turn_completion,
                cost_usd=turn_cost,
            )

        tau2_msg = agent_message_to_tau2_assistant(
            assistant_msg,
            prompt_tokens=turn_prompt,
            completion_tokens=turn_completion,
            cost_usd=turn_cost,
            latency_ms=turn_latency,
        )
        return tau2_msg, state
