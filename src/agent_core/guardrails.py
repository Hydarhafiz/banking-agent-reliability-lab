"""Domain-agnostic tool protocol and search-loop guardrails for agent_core."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_core.types import (
    AgentFeatureConfig,
    AgentMessage,
    AgentState,
    GuardTrigger,
    ToolCall,
    ToolSpec,
)

_READ_ONLY_NAME_PREFIXES = (
    "get_",
    "list_",
    "search",
    "find_",
    "read_",
    "query_",
    "grep",
    "kb_search",
)

_CLOCK_NAME_PATTERN = re.compile(
    r"(?:current_time|get_time|clock|current_timestamp|system_time|server_time|time_now|(?:^|_)now(?:_|$))",
    re.IGNORECASE,
)
_CLOCK_DESC_PATTERN = re.compile(
    r"\b(?:current time|current timestamp|current date and time|"
    r"system clock|clock time|time now)\b",
    re.IGNORECASE,
)

_TIMESTAMP_PATTERNS = (
    # ISO-8601 or YYYY-MM-DD[T ]HH:MM[:SS][.frac][tz]
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?"
        r"(?:Z|[+-]\d{2}:?\d{2}|[ ]?[A-Z]{2,5})?\b"
    ),
    # MM/DD/YYYY HH:MM[:SS][ AM/PM][ TZ]
    re.compile(
        r"\b\d{2}/\d{2}/\d{4}[ ]\d{2}:\d{2}(?::\d{2})?"
        r"(?:[ ]?(?:AM|PM|am|pm))?(?:[ ]?[A-Z]{2,5})?\b"
    ),
    # Standalone HH:MM:SS[.frac][ AM/PM][ TZ]
    re.compile(
        r"\b(?:[01]?\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?"
        r"(?:[ ]?(?:AM|PM|am|pm))?(?:[ ]?(?:Z|[A-Z]{2,5}|[+-]\d{2}:?\d{2}))?\b"
    ),
    # Standalone 12-hour HH:MM AM/PM [TZ]
    re.compile(r"\b(?:0?[1-9]|1[0-2]):[0-5]\d[ ]?(?:AM|PM|am|pm)(?:[ ]?[A-Z]{2,5})?\b"),
)
_TIMESTAMP_ARG_HINT_PATTERN = re.compile(
    r"(?:timestamp|time_verified|verified_at|created_at|updated_at|occurred_at|current_time)",
    re.IGNORECASE,
)
_PLACEHOLDER_TIMESTAMP_VALUES = frozenset(
    {
        "placeholder",
        "tbd",
        "todo",
        "unknown",
        "n/a",
        "na",
        "none",
        "current_time",
        "timestamp",
    }
)


@dataclass(frozen=True)
class BlockedToolResult:
    """Synthetic tool error/recovery payload produced when a guardrail blocks a call."""

    tool_call: ToolCall
    message: str
    trigger: GuardTrigger


@dataclass(frozen=True)
class GuardEvaluationResult:
    """Outcome of evaluating a turn's tool calls against active guardrails."""

    allowed_calls: list[ToolCall]
    blocked_results: list[BlockedToolResult]
    search_cap_blocked: bool = False
    search_cap_backoff_used: bool = False


def canonicalize_value(value: Any) -> Any:
    """Recursively normalize dicts, lists, and JSON-encoded strings for comparison."""
    if isinstance(value, Mapping):
        return {
            str(k): canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
            try:
                parsed = json.loads(stripped)
                return canonicalize_value(parsed)
            except json.JSONDecodeError:
                return stripped
        return value
    return value


def canonical_call_key(tool_name: str, arguments: Mapping[str, Any]) -> tuple[str, str]:
    """Return a deterministic (tool_name, canonical_json_args) identity key."""
    normalized = canonicalize_value(dict(arguments))
    return tool_name, json.dumps(normalized, sort_keys=True, ensure_ascii=True)


def normalize_search_query(tool_name: str, arguments: Mapping[str, Any]) -> tuple[str, str]:
    """Normalize a search query for exact/near-duplicate search detection."""
    raw_query = ""
    for key in ("query", "pattern", "q", "search_query"):
        if key in arguments and arguments[key] is not None:
            raw_query = str(arguments[key])
            break
    if not raw_query and arguments:
        raw_query = json.dumps(canonicalize_value(dict(arguments)), sort_keys=True)

    collapsed = " ".join(raw_query.strip().lower().split())
    if tool_name == "grep":
        return tool_name, collapsed

    tokens = sorted(set(re.findall(r"[a-z0-9_]+", collapsed)))
    if tokens:
        return tool_name, " ".join(tokens)
    return tool_name, collapsed


def is_mutating_tool(tool_name: str, tool_specs: Mapping[str, ToolSpec]) -> bool:
    """Determine whether a tool is non-read/mutating using ToolSpec metadata or generic prefixes."""
    spec = tool_specs.get(tool_name)
    if spec is not None and spec.mutates_state is not None:
        return spec.mutates_state
    lowered = tool_name.strip().lower()
    return not lowered.startswith(_READ_ONLY_NAME_PREFIXES)


def detect_clock_tool(tool_specs: Mapping[str, ToolSpec]) -> str | None:
    """Inspect active ToolSpecs for a zero-required-param read-only current-time/clock tool."""
    candidates: list[str] = []
    for spec in tool_specs.values():
        if is_mutating_tool(spec.name, tool_specs):
            continue
        required_params = spec.parameters.get("required") or []
        if required_params:
            continue
        if _CLOCK_NAME_PATTERN.search(spec.name) or _CLOCK_DESC_PATTERN.search(spec.description):
            candidates.append(spec.name)
    return sorted(candidates)[0] if candidates else None


def normalize_timestamp(value: str) -> str:
    """Normalize a timestamp string for grounded comparison across whitespace and casing."""
    return " ".join(value.strip().lower().split())


def extract_timestamps(text: str) -> list[str]:
    """Extract unique timestamp/datetime substrings from text in appearance order."""
    if not text:
        return []
    matches: list[tuple[int, int, str]] = []
    for pattern in _TIMESTAMP_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(s <= start and end <= e for s, e, _ in matches):
                continue
            matches.append((start, end, match.group(0)))
    matches.sort(key=lambda item: item[0])
    seen: set[str] = set()
    ordered: list[str] = []
    for _, _, raw in matches:
        norm = normalize_timestamp(raw)
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(raw)
    return ordered


def record_observed_timestamps(text: str | None, state: AgentState) -> None:
    """Record any timestamps observed in user messages or tool outputs into AgentState."""
    if not text:
        return
    for ts in extract_timestamps(text):
        state.observed_timestamps.add(normalize_timestamp(ts))


def _is_timestamp_observed(raw_ts: str, observed_timestamps: set[str]) -> bool:
    norm = normalize_timestamp(raw_ts)
    if not norm:
        return True
    return norm in observed_timestamps or any(norm in obs for obs in observed_timestamps)


def _is_placeholder_timestamp(
    arg_name: str,
    raw_value: str,
    spec: ToolSpec | None,
) -> bool:
    stripped = raw_value.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    is_placeholder = lowered in _PLACEHOLDER_TIMESTAMP_VALUES or (
        stripped.startswith("<") and stripped.endswith(">")
    )
    if not is_placeholder:
        return False

    if _TIMESTAMP_ARG_HINT_PATTERN.search(arg_name):
        return True
    if spec is not None:
        props = spec.parameters.get("properties")
        if isinstance(props, Mapping):
            prop_meta = props.get(arg_name)
            if isinstance(prop_meta, Mapping):
                desc = str(prop_meta.get("description") or "")
                if "timestamp" in desc.lower() or "current time" in desc.lower():
                    return True
    return False


def _iter_argument_timestamps(
    value: Any,
    *,
    arg_name: str = "",
    spec: ToolSpec | None = None,
) -> Iterator[tuple[str, str]]:
    """Recursively yield (arg_name, timestamp_substring) pairs from tool arguments."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _iter_argument_timestamps(item, arg_name=str(key), spec=spec)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_argument_timestamps(item, arg_name=arg_name, spec=spec)
        return
    if isinstance(value, str):
        effective_arg = arg_name or "arguments"
        extracted = extract_timestamps(value)
        if extracted:
            for ts in extracted:
                yield (effective_arg, ts)
        elif _is_placeholder_timestamp(effective_arg, value, spec):
            yield (effective_arg, value.strip())


def _format_unknown_tool_message(
    tool_name: str,
    active_tool_names: set[str],
    features: AgentFeatureConfig,
) -> str:
    available = ", ".join(sorted(active_tool_names))
    if (
        features.unlock_tool_name in active_tool_names
        and features.call_tool_name in active_tool_names
    ):
        return (
            f"Error: '{tool_name}' is not a direct tool in your active tool schema "
            f"(available direct tools: {available}). "
            f"If '{tool_name}' came from a retrieved knowledge document, unlock it first with "
            f"`{features.unlock_tool_name}({features.discoverable_tool_arg}='{tool_name}')`, "
            f"read the returned parameter schema, and then invoke it via "
            f"`{features.call_tool_name}`."
        )
    return f"Error: '{tool_name}' is not in your active tool schema. Available tools: {available}."


def _format_search_cap_message(
    consecutive_search_turns: int,
    *,
    non_search_tools: Sequence[str],
) -> str:
    non_search_hint = (
        f" Available non-search tools: {', '.join(non_search_tools)}." if non_search_tools else ""
    )
    return (
        f"Search-loop limit reached: you have made {consecutive_search_turns} "
        f"consecutive search-only turns with no read tool, action tool, or customer reply."
        f"{non_search_hint} "
        f"Review the documents already retrieved in context, call an available read/action tool "
        f"to check live records or execute the next required step, or respond to the customer."
    )


def evaluate_tool_calls(
    tool_calls: Sequence[ToolCall],
    *,
    state: AgentState,
    tool_specs: Mapping[str, ToolSpec],
    features: AgentFeatureConfig,
) -> GuardEvaluationResult:
    """Evaluate a turn's tool calls against enabled domain-agnostic guardrails."""
    active_tool_names = set(tool_specs.keys())
    search_tool_names = set(features.search_tool_names)
    non_search_tools = sorted(name for name in active_tool_names if name not in search_tool_names)
    allowed: list[ToolCall] = []
    blocked: list[BlockedToolResult] = []

    batch_search_keys: set[tuple[str, str]] = set()
    batch_mutating_key = state.last_executed_mutating_call
    clock_tool_name = detect_clock_tool(tool_specs) if features.ungrounded_timestamp_guard else None

    is_search_only_turn = bool(tool_calls) and all(
        tc.name in search_tool_names for tc in tool_calls
    )
    search_cap_armed = (
        features.consecutive_search_cap > 0
        and is_search_only_turn
        and state.consecutive_search_turns >= features.consecutive_search_cap
    )
    backoff_allowance = (
        1
        if (
            search_cap_armed
            and features.search_cap_backoff_blocks > 0
            and state.consecutive_search_cap_blocks >= features.search_cap_backoff_blocks
        )
        else 0
    )
    search_cap_blocked = False
    search_cap_backoff_used = False

    for tc in tool_calls:
        if features.unknown_tool_recovery and tc.name not in active_tool_names:
            msg = _format_unknown_tool_message(tc.name, active_tool_names, features)
            blocked.append(
                BlockedToolResult(
                    tool_call=tc,
                    message=msg,
                    trigger=GuardTrigger(
                        turn=state.turn_count,
                        guard_type="direct_unknown_tool",
                        tool_name=tc.name,
                        detail=tc.name,
                    ),
                )
            )
            continue

        if features.un_unlocked_tool_guard and tc.name == features.call_tool_name:
            target = str(tc.arguments.get(features.discoverable_tool_arg) or "").strip()
            if target and target not in state.unlocked_discoverable_tools:
                msg = (
                    f"Error: Discoverable tool '{target}' has not been unlocked yet. "
                    f"Call `{features.unlock_tool_name}` with "
                    f"`{features.discoverable_tool_arg}='{target}'` first to inspect its "
                    f"parameters before calling `{features.call_tool_name}`."
                )
                blocked.append(
                    BlockedToolResult(
                        tool_call=tc,
                        message=msg,
                        trigger=GuardTrigger(
                            turn=state.turn_count,
                            guard_type="un_unlocked_discoverable_tool",
                            tool_name=tc.name,
                            detail=target,
                        ),
                    )
                )
                continue

        if (
            clock_tool_name is not None
            and not state.clock_tool_called
            and is_mutating_tool(tc.name, tool_specs)
        ):
            canonical_args = canonicalize_value(dict(tc.arguments))
            tool_spec = tool_specs.get(tc.name)
            ungrounded = next(
                (
                    (arg_name, ts_val)
                    for arg_name, ts_val in _iter_argument_timestamps(
                        canonical_args, spec=tool_spec
                    )
                    if not _is_timestamp_observed(ts_val, state.observed_timestamps)
                ),
                None,
            )
            if ungrounded is not None:
                arg_name, ts_val = ungrounded
                msg = (
                    f"Blocked: argument `{arg_name}` contains a timestamp (`{ts_val}`) that was "
                    f"not observed in any user message or tool output. Call `{clock_tool_name}` "
                    f"first to get the exact current time, then retry."
                )
                blocked.append(
                    BlockedToolResult(
                        tool_call=tc,
                        message=msg,
                        trigger=GuardTrigger(
                            turn=state.turn_count,
                            guard_type="ungrounded_timestamp",
                            tool_name=tc.name,
                            detail=f"{arg_name}={ts_val}",
                        ),
                    )
                )
                continue

        if features.duplicate_mutating_guard and is_mutating_tool(tc.name, tool_specs):
            call_key = canonical_call_key(tc.name, tc.arguments)
            if batch_mutating_key is not None and call_key == batch_mutating_key:
                msg = (
                    f"Duplicate action blocked: `{tc.name}` with identical arguments already "
                    f"executed in this step sequence. Do not repeat the same non-read call; "
                    f"proceed to the next required step or respond to the user."
                )
                blocked.append(
                    BlockedToolResult(
                        tool_call=tc,
                        message=msg,
                        trigger=GuardTrigger(
                            turn=state.turn_count,
                            guard_type="duplicate_mutating_call",
                            tool_name=tc.name,
                            detail=call_key[1],
                        ),
                    )
                )
                continue
            batch_mutating_key = call_key

        if features.duplicate_search_blocker and tc.name in search_tool_names:
            search_key = normalize_search_query(tc.name, tc.arguments)
            if search_key in state.seen_search_keys or search_key in batch_search_keys:
                msg = (
                    "You already ran this search—review the retrieved results already in context, "
                    "try different keywords, or proceed with tool execution."
                )
                blocked.append(
                    BlockedToolResult(
                        tool_call=tc,
                        message=msg,
                        trigger=GuardTrigger(
                            turn=state.turn_count,
                            guard_type="duplicate_search",
                            tool_name=tc.name,
                            detail=search_key[1],
                        ),
                    )
                )
                continue
            batch_search_keys.add(search_key)

        if search_cap_armed:
            if backoff_allowance > 0:
                backoff_allowance -= 1
                search_cap_backoff_used = True
                allowed.append(tc)
                continue
            search_cap_blocked = True
            msg = _format_search_cap_message(
                state.consecutive_search_turns,
                non_search_tools=non_search_tools,
            )
            search_key = normalize_search_query(tc.name, tc.arguments)
            blocked.append(
                BlockedToolResult(
                    tool_call=tc,
                    message=msg,
                    trigger=GuardTrigger(
                        turn=state.turn_count,
                        guard_type="consecutive_search_cap",
                        tool_name=tc.name,
                        detail=(
                            f"consecutive_turns={state.consecutive_search_turns};"
                            f"backoff_blocks={state.consecutive_search_cap_blocks};"
                            f"query={search_key[1]}"
                        ),
                    ),
                )
            )
            continue

        allowed.append(tc)

    return GuardEvaluationResult(
        allowed_calls=allowed,
        blocked_results=blocked,
        search_cap_blocked=search_cap_blocked,
        search_cap_backoff_used=search_cap_backoff_used,
    )


def apply_incoming_messages(
    incoming_list: Sequence[AgentMessage],
    state: AgentState,
    *,
    tool_specs: Mapping[str, ToolSpec],
    features: AgentFeatureConfig,
) -> None:
    """Update session tracking state from incoming user and tool messages."""
    clock_tool_name = detect_clock_tool(tool_specs) if features.ungrounded_timestamp_guard else None
    for msg in incoming_list:
        if msg.role == "user":
            state.consecutive_search_turns = 0
            state.consecutive_search_cap_blocks = 0
            state.last_executed_mutating_call = None
            if features.ungrounded_timestamp_guard:
                record_observed_timestamps(msg.content, state)
            continue

        if msg.role != "tool" or not msg.tool_call_id:
            continue

        tc = state.pending_tool_calls.pop(msg.tool_call_id, None)
        if tc is None:
            continue

        resp_text = (msg.content or "").lstrip()
        is_error = resp_text.startswith("Error:")
        if is_error:
            continue

        if features.ungrounded_timestamp_guard:
            record_observed_timestamps(msg.content, state)
            if clock_tool_name is not None and tc.name == clock_tool_name:
                state.clock_tool_called = True

        if tc.name == features.unlock_tool_name:
            target = str(tc.arguments.get(features.discoverable_tool_arg) or "").strip()
            if target:
                state.unlocked_discoverable_tools.add(target)

        if is_mutating_tool(tc.name, tool_specs):
            state.last_executed_mutating_call = canonical_call_key(tc.name, tc.arguments)
