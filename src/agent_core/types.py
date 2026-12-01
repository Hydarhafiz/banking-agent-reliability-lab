"""Typed domain contracts for the pure banking support agent core."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal, Protocol

MessageRole = Literal["system", "user", "assistant", "tool"]

DEFAULT_SEARCH_TOOL_NAMES: tuple[str, ...] = (
    "KB_search",
    "grep",
    "KB_search_bm25",
    "KB_search_dense",
)


@dataclass(frozen=True)
class ToolSpec:
    """Provider-agnostic JSON-Schema tool specification."""

    name: str
    description: str
    parameters: dict[str, Any]
    mutates_state: bool | None = None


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
    cached_tokens: int = 0
    cost_usd: Decimal = Decimal("0")
    actual_billed_cost_usd: Decimal | None = None
    uncached_estimated_cost_usd: Decimal = Decimal("0")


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


@dataclass(frozen=True)
class AgentFeatureConfig:
    """Domain-agnostic feature flags controlling prompt grounding and harness guardrails."""

    tool_protocol_grounding: bool = False
    unknown_tool_recovery: bool = False
    un_unlocked_tool_guard: bool = False
    duplicate_mutating_guard: bool = False
    duplicate_search_blocker: bool = False
    consecutive_search_cap: int = 0
    search_cap_backoff_blocks: int = 2
    ungrounded_timestamp_guard: bool = False
    unlock_tool_name: str = "unlock_discoverable_agent_tool"
    call_tool_name: str = "call_discoverable_agent_tool"
    discoverable_tool_arg: str = "agent_tool_name"
    search_tool_names: tuple[str, ...] = DEFAULT_SEARCH_TOOL_NAMES

    def __post_init__(self) -> None:
        if self.consecutive_search_cap < 0:
            raise ValueError(
                f"consecutive_search_cap must be non-negative, got {self.consecutive_search_cap}"
            )
        if self.search_cap_backoff_blocks < 0:
            raise ValueError(
                "search_cap_backoff_blocks must be non-negative, "
                f"got {self.search_cap_backoff_blocks}"
            )

    @property
    def has_any_guardrail(self) -> bool:
        return any(
            (
                self.unknown_tool_recovery,
                self.un_unlocked_tool_guard,
                self.duplicate_mutating_guard,
                self.duplicate_search_blocker,
                self.consecutive_search_cap > 0,
                self.ungrounded_timestamp_guard,
            )
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> AgentFeatureConfig:
        """Build an AgentFeatureConfig from a JSON-like mapping with defaults."""
        if not raw:
            return cls()
        raw_search_names = raw.get("search_tool_names")
        search_tool_names = (
            tuple(str(name) for name in raw_search_names)
            if raw_search_names is not None
            else DEFAULT_SEARCH_TOOL_NAMES
        )
        raw_backoff = raw.get("search_cap_backoff_blocks")
        search_cap_backoff_blocks = 2 if raw_backoff is None else int(raw_backoff)
        return cls(
            tool_protocol_grounding=bool(raw.get("tool_protocol_grounding", False)),
            unknown_tool_recovery=bool(raw.get("unknown_tool_recovery", False)),
            un_unlocked_tool_guard=bool(raw.get("un_unlocked_tool_guard", False)),
            duplicate_mutating_guard=bool(raw.get("duplicate_mutating_guard", False)),
            duplicate_search_blocker=bool(raw.get("duplicate_search_blocker", False)),
            consecutive_search_cap=int(raw.get("consecutive_search_cap", 0) or 0),
            search_cap_backoff_blocks=search_cap_backoff_blocks,
            ungrounded_timestamp_guard=bool(raw.get("ungrounded_timestamp_guard", False)),
            unlock_tool_name=str(raw.get("unlock_tool_name", "unlock_discoverable_agent_tool")),
            call_tool_name=str(raw.get("call_tool_name", "call_discoverable_agent_tool")),
            discoverable_tool_arg=str(raw.get("discoverable_tool_arg", "agent_tool_name")),
            search_tool_names=search_tool_names,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature configuration to a plain JSON-friendly dict."""
        return {
            "tool_protocol_grounding": self.tool_protocol_grounding,
            "unknown_tool_recovery": self.unknown_tool_recovery,
            "un_unlocked_tool_guard": self.un_unlocked_tool_guard,
            "duplicate_mutating_guard": self.duplicate_mutating_guard,
            "duplicate_search_blocker": self.duplicate_search_blocker,
            "consecutive_search_cap": self.consecutive_search_cap,
            "search_cap_backoff_blocks": self.search_cap_backoff_blocks,
            "ungrounded_timestamp_guard": self.ungrounded_timestamp_guard,
            "unlock_tool_name": self.unlock_tool_name,
            "call_tool_name": self.call_tool_name,
            "discoverable_tool_arg": self.discoverable_tool_arg,
            "search_tool_names": list(self.search_tool_names),
        }


@dataclass
class GuardTrigger:
    """Recorded domain-agnostic guardrail intervention and recovery outcome."""

    turn: int
    guard_type: str
    tool_name: str
    detail: str
    recovered: bool = False


@dataclass
class AgentState:
    """Mutable per-conversation state tracked by BaselineBankingAgent."""

    messages: list[AgentMessage] = field(default_factory=list)
    turn_count: int = 0
    tool_calls_made: list[ToolCall] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    total_cost_usd: Decimal = Decimal("0")
    total_actual_billed_cost_usd: Decimal = Decimal("0")
    total_uncached_estimated_cost_usd: Decimal = Decimal("0")
    actual_cost_missing_turns: int = 0
    total_latency_ms: float = 0.0
    max_turn_prompt_tokens: int = 0
    long_context_turns_over_100k: int = 0
    stopped_reason: str | None = None
    unlocked_discoverable_tools: set[str] = field(default_factory=set)
    pending_tool_calls: dict[str, ToolCall] = field(default_factory=dict)
    last_executed_mutating_call: tuple[str, str] | None = None
    seen_search_keys: set[tuple[str, str]] = field(default_factory=set)
    consecutive_search_turns: int = 0
    consecutive_search_cap_blocks: int = 0
    clock_tool_called: bool = False
    observed_timestamps: set[str] = field(default_factory=set)
    guard_triggers: list[GuardTrigger] = field(default_factory=list)
    pending_recovery_indices: list[int] = field(default_factory=list)
