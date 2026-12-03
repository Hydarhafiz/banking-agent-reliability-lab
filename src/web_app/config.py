"""Configuration loader for the FastAPI Trace Replay and Live Sandbox app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_SANDBOX_MODEL = "openrouter/anthropic/claude-haiku-5.5"
_PLACEHOLDER_KEYS = frozenset({"your_openrouter_api_key_here", "changeme", ""})


@dataclass(frozen=True)
class WebAppSettings:
    """Typed runtime settings for Trace Replay and Passcode-Locked Live Sandbox."""

    demo_traces_dir: Path = Path("data/demo_traces")
    static_dir: Path = Path(__file__).resolve().parent / "static"
    openrouter_api_key: str = ""
    sandbox_access_code: str = ""
    sandbox_model: str = DEFAULT_SANDBOX_MODEL
    sandbox_max_turns: int = 24
    sandbox_max_session_cost_usd: Decimal = Decimal("0.25")
    sandbox_rate_limit_max: int = 20
    sandbox_rate_limit_window_s: int = 3600
    sandbox_session_ttl_s: int = 3600
    sandbox_max_sessions: int = 200

    def __post_init__(self) -> None:
        if self.sandbox_model.strip() == "openrouter/auto":
            raise ValueError("openrouter/auto is forbidden; pin an explicit OpenRouter model slug.")
        if self.sandbox_max_turns <= 0:
            raise ValueError("sandbox_max_turns must be positive.")
        if self.sandbox_max_session_cost_usd <= Decimal("0"):
            raise ValueError("sandbox_max_session_cost_usd must be positive.")

    @property
    def has_openrouter_key(self) -> bool:
        return self.openrouter_api_key.strip() not in _PLACEHOLDER_KEYS

    @property
    def has_access_code(self) -> bool:
        return bool(self.sandbox_access_code.strip())

    @property
    def sandbox_enabled(self) -> bool:
        return self.has_openrouter_key and self.has_access_code

    @property
    def sandbox_disabled_reason(self) -> str | None:
        if self.sandbox_enabled:
            return None
        missing: list[str] = []
        if not self.has_openrouter_key:
            missing.append("OPENROUTER_API_KEY")
        if not self.has_access_code:
            missing.append("SANDBOX_ACCESS_CODE")
        return (
            "Live Sandbox is disabled because required server secret(s) are unset: "
            f"{', '.join(missing)}. Public Trace Replay remains 100% available at $0 API cost."
        )


def load_settings(*, load_env_file: bool = True) -> WebAppSettings:
    """Load runtime settings from environment variables without mutating secrets."""
    if load_env_file:
        load_dotenv(override=False)
    raw_traces_dir = os.environ.get("DEMO_TRACES_DIR", "data/demo_traces")
    raw_model = os.environ.get("SANDBOX_MODEL", DEFAULT_SANDBOX_MODEL).strip()
    return WebAppSettings(
        demo_traces_dir=Path(raw_traces_dir),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
        sandbox_access_code=os.environ.get("SANDBOX_ACCESS_CODE", "").strip(),
        sandbox_model=raw_model or DEFAULT_SANDBOX_MODEL,
        sandbox_max_turns=int(os.environ.get("SANDBOX_MAX_TURNS", "24")),
        sandbox_max_session_cost_usd=Decimal(
            os.environ.get("SANDBOX_MAX_SESSION_COST_USD", "0.25")
        ),
        sandbox_rate_limit_max=int(os.environ.get("SANDBOX_RATE_LIMIT_MAX", "20")),
        sandbox_rate_limit_window_s=int(os.environ.get("SANDBOX_RATE_LIMIT_WINDOW_S", "3600")),
        sandbox_session_ttl_s=int(os.environ.get("SANDBOX_SESSION_TTL_S", "3600")),
    )
