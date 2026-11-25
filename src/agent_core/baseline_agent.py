"""Minimal baseline banking support agent with bounded turns and state tracking."""

from __future__ import annotations

from collections.abc import Sequence

from agent_core.types import (
    AgentMessage,
    AgentState,
    LLMClient,
    ToolSpec,
)

BASELINE_AGENT_INSTRUCTION = (
    "You are a banking customer support agent. Follow the domain policy provided below.\n"
    "In each turn you may either call one or more tools to retrieve policies or execute actions, "
    "or send a clear response to the customer. Never invent policies or tool outputs."
)


def build_system_prompt(domain_policy: str) -> str:
    """Compose the baseline system prompt from standard instructions and domain policy."""
    return (
        f"<instructions>\n{BASELINE_AGENT_INSTRUCTION}\n</instructions>\n\n"
        f"<policy>\n{domain_policy.strip()}\n</policy>"
    )


class BaselineBankingAgent:
    """Minimal turn-bounded banking agent decoupled from benchmark frameworks."""

    def __init__(
        self,
        llm_client: LLMClient,
        tools: Sequence[ToolSpec],
        domain_policy: str,
        *,
        max_turns: int = 20,
    ) -> None:
        if max_turns <= 0:
            raise ValueError(f"max_turns must be positive, got {max_turns}")
        self.llm_client = llm_client
        self.tools = list(tools)
        self.domain_policy = domain_policy
        self.max_turns = max_turns
        self.system_prompt = build_system_prompt(domain_policy)

    def init_state(
        self,
        initial_messages: Sequence[AgentMessage] = (),
    ) -> AgentState:
        """Create initial AgentState seeded with the system prompt and optional prior messages."""
        messages = [AgentMessage(role="system", content=self.system_prompt)]
        messages.extend(initial_messages)
        return AgentState(messages=messages)

    def step(
        self,
        incoming: AgentMessage | Sequence[AgentMessage],
        state: AgentState,
    ) -> tuple[AgentMessage, AgentState]:
        """Process one incoming user/tool turn and produce the next assistant message."""
        incoming_list = [incoming] if isinstance(incoming, AgentMessage) else list(incoming)
        state.messages.extend(incoming_list)

        if state.turn_count >= self.max_turns:
            state.stopped_reason = "max_turns_reached"
            bounded_reply = AgentMessage(
                role="assistant",
                content=(
                    "I have reached the maximum turn limit for this conversation. "
                    "Please contact a human specialist for further assistance."
                ),
            )
            state.messages.append(bounded_reply)
            return bounded_reply, state

        response = self.llm_client.complete(state.messages, self.tools)
        state.turn_count += 1
        state.total_prompt_tokens += response.usage.prompt_tokens
        state.total_completion_tokens += response.usage.completion_tokens
        state.total_cost_usd += response.usage.cost_usd
        state.total_latency_ms += response.latency_ms
        if response.tool_calls:
            state.tool_calls_made.extend(response.tool_calls)

        # Normalize empty responses so downstream half-duplex validators never fail.
        content = response.content
        if not response.tool_calls and (content is None or not content.strip()):
            content = "I am unable to provide a response right now. Please try again."

        assistant_message = AgentMessage(
            role="assistant",
            content=content,
            tool_calls=response.tool_calls,
        )
        state.messages.append(assistant_message)
        return assistant_message, state
