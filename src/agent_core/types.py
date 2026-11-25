"""Typed domain contracts for the pure banking support agent core."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, Protocol

MessageRole = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolSpec:
    """Provider-agnostic JSON-Schema tool specification."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool invocation emitted by an assistant turn."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AgentMessage:
    """Normalized conversation message inside agent_core."""

    role: MessageRole
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    @property
    def is_tool_call(self) -> bool:
        return bool(self.tool_calls)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts and exact USD cost for a single LLM completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Decimal = Decimal("0")


@dataclass(frozen=True)
class LLMResponse:
    """Normalized completion response from an LLMClient."""

    content: str | None
    tool_calls: tuple[ToolCall, ...]
    usage: TokenUsage
    latency_ms: float
    model: str
    finish_reason: str | None = None


class LLMClient(Protocol):
    """Protocol implemented by live LiteLLM clients and deterministic test fakes."""

    def complete(
        self,
        messages: list[AgentMessage],
        tools: list[ToolSpec],
    ) -> LLMResponse:
        """Execute one chat completion turn."""
        ...


@dataclass
class AgentState:
    """Mutable per-conversation state tracked by BaselineBankingAgent."""

    messages: list[AgentMessage] = field(default_factory=list)
    turn_count: int = 0
    tool_calls_made: list[ToolCall] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: Decimal = Decimal("0")
    total_latency_ms: float = 0.0
    stopped_reason: str | None = None
