"""Minimal baseline banking support agent with bounded turns and modular guardrails."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agent_core.guardrails import (
    apply_incoming_messages,
    detect_clock_tool,
    evaluate_tool_calls,
    normalize_search_query,
    record_observed_timestamps,
)
from agent_core.types import (
    AgentFeatureConfig,
    AgentMessage,
    AgentState,
    LLMClient,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

BASELINE_AGENT_INSTRUCTION = (
    "You are a banking customer support agent. Follow the domain policy provided below.\n"
    "In each turn you may either call one or more tools to retrieve policies or execute actions, "
    "or send a clear response to the customer. Never invent policies or tool outputs."
)

TOOL_PROTOCOL_GROUNDING_INSTRUCTION = (
    "\nGeneral tool-use protocol:\n"
    "1. Discoverable tools protocol: Never call a tool mentioned inside a knowledge document "
    "directly by name. Always use the two-step unlock-then-call tools provided in your tool "
    "schema (`unlock_discoverable_agent_tool` -> `call_discoverable_agent_tool`), reading the "
    "returned parameter specification before invoking it.\n"
    "2. Verify before acting and never guess: Always read live values (timestamps, IDs, "
    "account records, statuses) from read tools before passing them into actions; never "
    "invent placeholder values; complete all required verification and action steps before "
    "closing the chat."
)


def build_system_prompt(
    domain_policy: str,
    *,
    features: AgentFeatureConfig | None = None,
) -> str:
    """Compose the system prompt from baseline instructions, optional grounding, and policy."""
    instructions = BASELINE_AGENT_INSTRUCTION
    if features is not None and features.tool_protocol_grounding:
        instructions = f"{instructions}\n{TOOL_PROTOCOL_GROUNDING_INSTRUCTION}"
    return (
        f"<instructions>\n{instructions}\n</instructions>\n\n"
        f"<policy>\n{domain_policy.strip()}\n</policy>"
    )


class BaselineBankingAgent:
    """Turn-bounded support agent decoupled from benchmark frameworks."""

    def __init__(
        self,
        llm_client: LLMClient,
        tools: Sequence[ToolSpec],
        domain_policy: str,
        *,
        max_turns: int = 20,
        features: AgentFeatureConfig | None = None,
        pre_llm_call: Callable[[], None] | None = None,
    ) -> None:
        if max_turns <= 0:
            raise ValueError(f"max_turns must be positive, got {max_turns}")
        self.llm_client = llm_client
        self.tools = list(tools)
        self.tool_specs_by_name = {tool.name: tool for tool in self.tools}
        self.domain_policy = domain_policy
        self.max_turns = max_turns
        self.features = features or AgentFeatureConfig()
        self.pre_llm_call = pre_llm_call
        self.system_prompt = build_system_prompt(domain_policy, features=self.features)
        self._search_tool_names = set(self.features.search_tool_names)

    def init_state(
        self,
        initial_messages: Sequence[AgentMessage] = (),
    ) -> AgentState:
        """Create initial AgentState seeded with the system prompt and optional prior messages."""
        messages = [AgentMessage(role="system", content=self.system_prompt)]
        messages.extend(initial_messages)
        state = AgentState(messages=messages)
        self._hydrate_prior_history(initial_messages, state)
        return state

    def _hydrate_prior_history(
        self,
        initial_messages: Sequence[AgentMessage],
        state: AgentState,
    ) -> None:
        """Replay unlocked discoverable tools and observed timestamps from prior history."""
        if not initial_messages:
            return
        clock_tool_name = (
            detect_clock_tool(self.tool_specs_by_name)
            if self.features.ungrounded_timestamp_guard
            else None
        )
        prior_calls: dict[str, ToolCall] = {}
        for msg in initial_messages:
            if msg.role == "user":
                if self.features.ungrounded_timestamp_guard:
                    record_observed_timestamps(msg.content, state)
                continue
            if msg.role == "assistant" and msg.tool_calls:
                for tc in msg.tool_calls:
                    prior_calls[tc.id] = tc
            elif msg.role == "tool" and msg.tool_call_id:
                tc = prior_calls.pop(msg.tool_call_id, None)
                if tc is None:
                    continue
                is_error = (msg.content or "").lstrip().startswith("Error:")
                if is_error:
                    continue
                if self.features.ungrounded_timestamp_guard:
                    record_observed_timestamps(msg.content, state)
                    if clock_tool_name is not None and tc.name == clock_tool_name:
                        state.clock_tool_called = True
                if tc.name == self.features.unlock_tool_name:
                    target = str(
                        tc.arguments.get(self.features.discoverable_tool_arg) or ""
                    ).strip()
                    if target:
                        state.unlocked_discoverable_tools.add(target)

    def _record_usage(self, state: AgentState, usage: TokenUsage) -> None:
        state.total_prompt_tokens += usage.prompt_tokens
        state.total_completion_tokens += usage.completion_tokens
        state.total_cached_tokens += usage.cached_tokens
        state.max_turn_prompt_tokens = max(state.max_turn_prompt_tokens, usage.prompt_tokens)
        if usage.prompt_tokens >= 100_000:
            state.long_context_turns_over_100k += 1
        state.total_cost_usd += usage.cost_usd
        if usage.actual_billed_cost_usd is not None:
            state.total_actual_billed_cost_usd += usage.actual_billed_cost_usd
        else:
            state.total_actual_billed_cost_usd += usage.cost_usd
            state.actual_cost_missing_turns += 1
        uncached = usage.uncached_estimated_cost_usd
        state.total_uncached_estimated_cost_usd += (
            uncached if uncached > 0 or usage.prompt_tokens == 0 else usage.cost_usd
        )

    def _resolve_pending_recoveries(self, state: AgentState, *, recovered: bool) -> None:
        if not state.pending_recovery_indices:
            return
        if recovered:
            for idx in state.pending_recovery_indices:
                state.guard_triggers[idx].recovered = True
        state.pending_recovery_indices.clear()

    def _bounded_max_turns_reply(self, state: AgentState) -> AgentMessage:
        self._resolve_pending_recoveries(state, recovered=False)
        state.stopped_reason = "max_turns_reached"
        bounded_reply = AgentMessage(
            role="assistant",
            content=(
                "I have reached the maximum turn limit for this conversation. "
                "Please contact a human specialist for further assistance."
            ),
        )
        state.messages.append(bounded_reply)
        return bounded_reply

    def step(
        self,
        incoming: AgentMessage | Sequence[AgentMessage],
        state: AgentState,
    ) -> tuple[AgentMessage, AgentState]:
        """Process one incoming user/tool turn and produce the next assistant message."""
        incoming_list = [incoming] if isinstance(incoming, AgentMessage) else list(incoming)
        state.messages.extend(incoming_list)
        if self.features.has_any_guardrail:
            apply_incoming_messages(
                incoming_list,
                state,
                tool_specs=self.tool_specs_by_name,
                features=self.features,
            )

        while True:
            if state.turn_count >= self.max_turns:
                return self._bounded_max_turns_reply(state), state

            if self.pre_llm_call is not None:
                self.pre_llm_call()

            response = self.llm_client.complete(state.messages, self.tools)
            state.turn_count += 1
            self._record_usage(state, response.usage)
            state.total_latency_ms += response.latency_ms
            if response.tool_calls:
                state.tool_calls_made.extend(response.tool_calls)

            if not response.tool_calls:
                self._resolve_pending_recoveries(state, recovered=True)
                state.consecutive_search_turns = 0
                state.consecutive_search_cap_blocks = 0
                # Normalize empty responses so downstream half-duplex validators never fail.
                content = response.content
                if content is None or not content.strip():
                    content = "I am unable to provide a response right now. Please try again."
                assistant_message = AgentMessage(
                    role="assistant",
                    content=content,
                    tool_calls=(),
                )
                state.messages.append(assistant_message)
                return assistant_message, state

            if not self.features.has_any_guardrail:
                assistant_message = AgentMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
                state.messages.append(assistant_message)
                return assistant_message, state

            evaluation = evaluate_tool_calls(
                response.tool_calls,
                state=state,
                tool_specs=self.tool_specs_by_name,
                features=self.features,
            )
            allowed_calls = evaluation.allowed_calls
            blocked_results = evaluation.blocked_results

            self._resolve_pending_recoveries(state, recovered=(not blocked_results))

            if evaluation.search_cap_backoff_used:
                # Re-arm the cap after allowing one fresh non-duplicate search past cooldown.
                state.consecutive_search_cap_blocks = 0
            elif evaluation.search_cap_blocked:
                state.consecutive_search_cap_blocks += 1

            if blocked_results:
                new_indices: list[int] = []
                for item in blocked_results:
                    state.guard_triggers.append(item.trigger)
                    new_indices.append(len(state.guard_triggers) - 1)
                state.pending_recovery_indices.extend(new_indices)

            # Record the full assistant message in agent_core conversation history, plus any
            # synthetic tool recovery responses for blocked tool calls.
            recorded_assistant = AgentMessage(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
            state.messages.append(recorded_assistant)
            for item in blocked_results:
                state.messages.append(
                    AgentMessage(
                        role="tool",
                        tool_call_id=item.tool_call.id,
                        name=item.tool_call.name,
                        content=item.message,
                    )
                )

            if not allowed_calls:
                # All tool calls in this turn were blocked; let the LLM recover on the next turn.
                continue

            for tc in allowed_calls:
                state.pending_tool_calls[tc.id] = tc
                if tc.name in self._search_tool_names:
                    state.seen_search_keys.add(normalize_search_query(tc.name, tc.arguments))

            if (
                all(tc.name in self._search_tool_names for tc in allowed_calls)
                and not blocked_results
            ):
                state.consecutive_search_turns += 1
            elif any(tc.name not in self._search_tool_names for tc in allowed_calls):
                state.consecutive_search_turns = 0
                state.consecutive_search_cap_blocks = 0

            returned_assistant = AgentMessage(
                role="assistant",
                content=response.content,
                tool_calls=tuple(allowed_calls),
            )
            return returned_assistant, state
