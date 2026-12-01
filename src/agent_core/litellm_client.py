"""LiteLLM-backed LLMClient implementation for pinned OpenRouter models."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

import litellm

from agent_core.types import (
    AgentMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

FORBIDDEN_MODEL_SLUGS = frozenset({"openrouter/auto"})
ONE_MILLION = Decimal("1000000")
_OMITTED_SAMPLING_PARAMS = ("temperature", "top_p", "top_k")
_THINKING_BLOCK_TYPES = frozenset({"thinking", "reasoning", "redacted_thinking"})
_PASSTHROUGH_REASONING_PARAMS = ("reasoning_effort", "reasoning", "include_reasoning")


def _supports_openrouter_anthropic_caching(model: str) -> bool:
    lowered = model.strip().lower()
    return lowered.startswith("openrouter/") and ("anthropic/" in lowered or "claude" in lowered)


def compute_token_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    prompt_price_per_1m: Decimal | None,
    completion_price_per_1m: Decimal | None,
) -> Decimal:
    """Compute exact USD cost from token counts and per-1M token Decimal rates."""
    prompt_rate = prompt_price_per_1m if prompt_price_per_1m is not None else Decimal("0")
    completion_rate = (
        completion_price_per_1m if completion_price_per_1m is not None else Decimal("0")
    )
    prompt_cost = (Decimal(prompt_tokens) * prompt_rate) / ONE_MILLION
    completion_cost = (Decimal(completion_tokens) * completion_rate) / ONE_MILLION
    return prompt_cost + completion_cost


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_non_negative_decimal(raw_value: Any) -> Decimal | None:
    if raw_value is None or raw_value == "":
        return None
    try:
        parsed = Decimal(str(raw_value))
    except (InvalidOperation, ValueError):
        return None
    if parsed < Decimal("0"):
        return None
    return parsed


def extract_cached_tokens(usage_obj: Any) -> int:
    """Extract cached prompt tokens from OpenRouter/OpenAI usage payloads."""
    details = _get_field(usage_obj, "prompt_tokens_details")
    cached = _get_field(details, "cached_tokens")
    if cached is None:
        cached = _get_field(usage_obj, "cached_tokens")
    if cached is None:
        cached = _get_field(usage_obj, "cache_read_input_tokens")
    try:
        return max(0, int(cached or 0))
    except (TypeError, ValueError):
        return 0


def extract_openrouter_billed_cost(response: Any, usage_obj: Any) -> Decimal | None:
    """Extract OpenRouter's reported actual billed USD cost when present."""
    usage_cost = _to_non_negative_decimal(_get_field(usage_obj, "cost"))
    if usage_cost is not None:
        return usage_cost

    hidden_params = getattr(response, "_hidden_params", None)
    if isinstance(hidden_params, Mapping):
        hidden_cost = _to_non_negative_decimal(
            hidden_params.get("llm_provider-x-litellm-response-cost")
        )
        if hidden_cost is not None:
            return hidden_cost
        additional_headers = hidden_params.get("additional_headers")
        if isinstance(additional_headers, Mapping):
            header_cost = _to_non_negative_decimal(
                additional_headers.get("llm_provider-x-litellm-response-cost")
            )
            if header_cost is not None:
                return header_cost

    return None


def extract_usage_metrics(
    response: Any,
    *,
    prompt_price_per_1m: Decimal | None = None,
    completion_price_per_1m: Decimal | None = None,
) -> TokenUsage:
    """Extract token counts, cached tokens, actual billed cost, and list-price upper bound."""
    usage_obj = _get_field(response, "usage")
    prompt_tokens = int(_get_field(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(_get_field(usage_obj, "completion_tokens", 0) or 0)
    total_tokens = int(
        _get_field(usage_obj, "total_tokens", prompt_tokens + completion_tokens)
        or (prompt_tokens + completion_tokens)
    )
    cached_tokens = extract_cached_tokens(usage_obj)
    uncached_estimated = compute_token_cost_usd(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_price_per_1m=prompt_price_per_1m,
        completion_price_per_1m=completion_price_per_1m,
    )
    actual_billed = extract_openrouter_billed_cost(response, usage_obj)

    if actual_billed is not None:
        resolved_cost = actual_billed
    else:
        resolved_cost = _fallback_litellm_or_list_cost(
            response=response,
            uncached_estimated=uncached_estimated,
        )

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        cost_usd=resolved_cost,
        actual_billed_cost_usd=actual_billed,
        uncached_estimated_cost_usd=uncached_estimated,
    )


def _fallback_litellm_or_list_cost(
    *,
    response: Any,
    uncached_estimated: Decimal,
) -> Decimal:
    try:
        litellm_cost = litellm.completion_cost(completion_response=response)
        parsed = _to_non_negative_decimal(litellm_cost)
        if parsed is not None and parsed > Decimal("0"):
            return parsed
    except Exception:
        pass
    return uncached_estimated


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
            return {"_raw_value": parsed}
        except json.JSONDecodeError:
            return {"_invalid_json": raw_args}
    return {"_raw_value": str(raw_args)}


def _extract_message_text(raw_content: Any) -> str | None:
    """Extract plain assistant text from string or structured thinking/text content blocks."""
    if raw_content is None:
        return None
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, (list, tuple)):
        text_parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str):
                if block:
                    text_parts.append(block)
                continue
            block_type = str(_get_field(block, "type", "") or "").strip().lower()
            if block_type in _THINKING_BLOCK_TYPES:
                continue
            if block_type in {"", "text", "output_text"}:
                text = _get_field(block, "text")
                if text is None and block_type in {"text", "output_text"}:
                    text = _get_field(block, "content")
                if isinstance(text, str) and text:
                    text_parts.append(text)
        if not text_parts:
            return None
        return "\n".join(text_parts)
    return str(raw_content)


def _extract_tool_calls(raw_message: Any) -> tuple[ToolCall, ...]:
    """Normalize tool calls from object- or mapping-shaped LiteLLM assistant messages."""
    raw_tool_calls = _get_field(raw_message, "tool_calls") or []
    parsed: list[ToolCall] = []
    for idx, tc in enumerate(raw_tool_calls):
        fn = _get_field(tc, "function")
        name = str(_get_field(fn, "name", "") or "")
        raw_args = _get_field(fn, "arguments")
        parsed.append(
            ToolCall(
                id=str(_get_field(tc, "id", "") or f"call_{idx}"),
                name=name,
                arguments=_parse_tool_arguments(raw_args),
            )
        )
    return tuple(parsed)


def _to_openai_messages(messages: list[AgentMessage]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "tool":
            payload.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content or "",
                }
            )
            continue

        entry: dict[str, Any] = {
            "role": msg.role,
            "content": msg.content,
        }
        if msg.role == "assistant" and msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]
        payload.append(entry)

    # Never send a trailing assistant prefill message (models like Claude Haiku 5.5 return 400).
    while payload and payload[-1]["role"] == "assistant" and not payload[-1].get("tool_calls"):
        payload.pop()
    if not payload or payload[-1]["role"] in {"assistant", "system"}:
        raise ValueError(
            "Conversation must end with a user or tool message; "
            "trailing assistant prefill is not supported."
        )
    return payload


def _to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]


class LiteLLMClient:
    """Thin LiteLLM wrapper enforcing pinned OpenRouter slugs and exact cost tracking."""

    def __init__(
        self,
        model: str,
        *,
        temperature: float | None = 0.0,
        prompt_price_per_1m: Decimal | None = None,
        completion_price_per_1m: Decimal | None = None,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Model slug must be a non-empty string.")
        if model.strip() in FORBIDDEN_MODEL_SLUGS:
            raise ValueError(f"Model slug {model!r} is forbidden; pin an explicit OpenRouter slug.")

        self.model = model.strip()
        self.temperature = temperature
        self.prompt_price_per_1m = prompt_price_per_1m
        self.completion_price_per_1m = completion_price_per_1m
        self.extra_kwargs = dict(extra_kwargs or {})

    def build_completion_kwargs(
        self,
        messages: list[AgentMessage],
        tools: list[ToolSpec],
    ) -> dict[str, Any]:
        """Build the sanitized LiteLLM completion keyword payload."""
        openai_messages = _to_openai_messages(messages)
        openai_tools = _to_openai_tools(tools)

        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": openai_messages,
            **self.extra_kwargs,
        }
        if self.temperature is not None:
            call_kwargs["temperature"] = self.temperature
        else:
            for param in _OMITTED_SAMPLING_PARAMS:
                call_kwargs.pop(param, None)

        reasoning_keys = [key for key in _PASSTHROUGH_REASONING_PARAMS if key in call_kwargs]
        if reasoning_keys:
            existing_allowed = list(call_kwargs.get("allowed_openai_params") or [])
            call_kwargs["allowed_openai_params"] = list(
                dict.fromkeys([*existing_allowed, *reasoning_keys])
            )

        if (
            _supports_openrouter_anthropic_caching(self.model)
            and "cache_control" not in call_kwargs
        ):
            extra_body = dict(call_kwargs.get("extra_body") or {})
            extra_body.setdefault("cache_control", {"type": "ephemeral"})
            call_kwargs["extra_body"] = extra_body

        if openai_tools is not None:
            call_kwargs["tools"] = openai_tools
            call_kwargs["tool_choice"] = "auto"
        return call_kwargs

    def complete(
        self,
        messages: list[AgentMessage],
        tools: list[ToolSpec],
    ) -> LLMResponse:
        call_kwargs = self.build_completion_kwargs(messages, tools)

        start = time.perf_counter()
        response = litellm.completion(**call_kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        choice = response.choices[0]
        raw_message = choice.message
        content = _extract_message_text(_get_field(raw_message, "content"))
        tool_calls = _extract_tool_calls(raw_message)

        usage = extract_usage_metrics(
            response,
            prompt_price_per_1m=self.prompt_price_per_1m,
            completion_price_per_1m=self.completion_price_per_1m,
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            latency_ms=latency_ms,
            model=self.model,
            finish_reason=_get_field(choice, "finish_reason"),
        )
