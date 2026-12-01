"""OpenRouter model catalog verification and live pricing lookup."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
ONE_MILLION = Decimal("1000000")


@dataclass(frozen=True)
class ModelInfo:
    """Verified OpenRouter model availability, tool support, and per-1M token pricing."""

    slug: str
    openrouter_id: str
    available: bool
    supports_tools: bool
    prompt_price_per_1m: Decimal | None = None
    completion_price_per_1m: Decimal | None = None
    matching_candidates: tuple[str, ...] = ()
    supported_parameters: tuple[str, ...] = ()
    long_context_threshold_tokens: int | None = None


def strip_openrouter_prefix(slug: str) -> str:
    """Convert LiteLLM OpenRouter slug ('openrouter/org/model') to OpenRouter API id."""
    cleaned = slug.strip()
    if cleaned.startswith("openrouter/"):
        return cleaned[len("openrouter/") :]
    return cleaned


def _parse_per_1m_price(raw_per_token: Any) -> Decimal | None:
    if raw_per_token is None or raw_per_token == "":
        return None
    try:
        per_token = Decimal(str(raw_per_token))
    except (InvalidOperation, ValueError):
        return None
    if per_token < Decimal("0"):
        return None
    return per_token * ONE_MILLION


def _find_candidates(target_id: str, catalog_ids: Sequence[str]) -> tuple[str, ...]:
    family_hint = target_id.split("/")[0].lower() if "/" in target_id else target_id.lower()
    matches = [cid for cid in sorted(catalog_ids) if family_hint in cid.lower()]
    return tuple(matches[:8])


def check_openrouter_models(
    model_slugs: Sequence[str],
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 20.0,
) -> dict[str, ModelInfo]:
    """Verify exact OpenRouter model slugs, tool support, and per-1M pricing."""
    if client is None:
        with httpx.Client(timeout=timeout_seconds) as owned_client:
            response = owned_client.get(OPENROUTER_MODELS_URL)
            response.raise_for_status()
            payload = response.json()
    else:
        response = client.get(OPENROUTER_MODELS_URL)
        response.raise_for_status()
        payload = response.json()

    entries = payload.get("data") or []
    by_id: dict[str, dict[str, Any]] = {
        str(entry["id"]): entry for entry in entries if isinstance(entry, dict) and "id" in entry
    }
    all_ids = list(by_id.keys())

    results: dict[str, ModelInfo] = {}
    for slug in model_slugs:
        openrouter_id = strip_openrouter_prefix(slug)
        entry = by_id.get(openrouter_id)
        if entry is None:
            results[slug] = ModelInfo(
                slug=slug,
                openrouter_id=openrouter_id,
                available=False,
                supports_tools=False,
                matching_candidates=_find_candidates(openrouter_id, all_ids),
            )
            continue

        supported_params = tuple(str(p) for p in (entry.get("supported_parameters") or []))
        supports_tools = "tools" in supported_params
        pricing = entry.get("pricing") or {}
        overrides = pricing.get("overrides") or []
        long_context_threshold: int | None = None
        if isinstance(overrides, list):
            for ov in overrides:
                if isinstance(ov, dict) and ov.get("min_prompt_tokens") is not None:
                    try:
                        long_context_threshold = int(ov["min_prompt_tokens"])
                        break
                    except (TypeError, ValueError):
                        pass
        results[slug] = ModelInfo(
            slug=slug,
            openrouter_id=openrouter_id,
            available=True,
            supports_tools=supports_tools,
            prompt_price_per_1m=_parse_per_1m_price(pricing.get("prompt")),
            completion_price_per_1m=_parse_per_1m_price(pricing.get("completion")),
            supported_parameters=supported_params,
            long_context_threshold_tokens=long_context_threshold,
        )

    return results
