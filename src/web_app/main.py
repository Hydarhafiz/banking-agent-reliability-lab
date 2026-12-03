"""FastAPI application serving Public Trace Replay and Passcode-Locked Live Sandbox."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_core import LLMClient
from web_app import __version__
from web_app.config import WebAppSettings, load_settings
from web_app.replay_store import ReplayNotFoundError, ReplayStore
from web_app.sandbox_env import SANDBOX_SCENARIOS
from web_app.sandbox_manager import (
    SandboxManager,
    SandboxScenarioNotFoundError,
    SandboxSessionNotFoundError,
)
from web_app.security import (
    SlidingWindowRateLimiter,
    extract_client_ip,
    verify_sandbox_passcode,
)

FROZEN_AGENT_CORE_REV = "d5a87ac4"


class CreateSessionRequest(BaseModel):
    scenario_id: str = Field(..., min_length=1, max_length=64)


class SendMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


def create_app(
    *,
    settings: WebAppSettings | None = None,
    llm_client_factory: Callable[[], LLMClient] | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    resolved_settings = settings or load_settings()
    replay_store = ReplayStore(resolved_settings.demo_traces_dir)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved_settings.sandbox_rate_limit_max,
        window_seconds=resolved_settings.sandbox_rate_limit_window_s,
        clock=clock,
    )
    sandbox_manager = SandboxManager(
        resolved_settings,
        llm_client_factory=llm_client_factory,
        clock=clock,
    )

    app = FastAPI(
        title="Banking Agent Reliability Lab",
        version=__version__,
        description="Public M3 Trace Replay and Passcode-Locked Live Sandbox.",
    )

    if resolved_settings.static_dir.is_dir():
        app.mount(
            "/static",
            StaticFiles(directory=str(resolved_settings.static_dir)),
            name="static",
        )

    def _guard_sandbox_request(request: Request, passcode: str | None) -> None:
        if not resolved_settings.sandbox_enabled:
            raise HTTPException(
                status_code=503,
                detail=resolved_settings.sandbox_disabled_reason,
            )
        client_ip = extract_client_ip(request)
        decision = rate_limiter.check_and_record(client_ip)
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Sandbox rate limit exceeded "
                    f"({resolved_settings.sandbox_rate_limit_max} requests/hour). "
                    f"Retry in {decision.retry_after_s}s."
                ),
                headers={"Retry-After": str(decision.retry_after_s)},
            )
        if not verify_sandbox_passcode(passcode, resolved_settings.sandbox_access_code):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-Sandbox-Passcode.",
            )

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = resolved_settings.static_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app_version": __version__,
            "agent_core_version": FROZEN_AGENT_CORE_REV,
            "agent_core_mode": "frozen_h2_python_guardrails",
            "replay_scenarios_loaded": replay_store.scenario_count,
            "sandbox_enabled": resolved_settings.sandbox_enabled,
            "sandbox_disabled_reason": resolved_settings.sandbox_disabled_reason,
        }

    @app.get("/api/replays")
    def list_replays() -> dict[str, Any]:
        return replay_store.get_manifest_payload()

    @app.get("/api/replays/{scenario_id}")
    def get_replay(scenario_id: str) -> dict[str, Any]:
        try:
            return replay_store.get_scenario_payload(scenario_id)
        except ReplayNotFoundError as exc:
            raise HTTPException(
                status_code=404, detail=f"Scenario '{scenario_id}' not found."
            ) from exc

    @app.get("/api/sandbox/scenarios")
    def list_sandbox_scenarios() -> dict[str, Any]:
        return {
            "sandbox_enabled": resolved_settings.sandbox_enabled,
            "sandbox_disabled_reason": resolved_settings.sandbox_disabled_reason,
            "max_turns": resolved_settings.sandbox_max_turns,
            "max_session_cost_usd": f"{resolved_settings.sandbox_max_session_cost_usd:.2f}",
            "rate_limit_per_hour": resolved_settings.sandbox_rate_limit_max,
            "scenarios": [asdict(meta) for meta in SANDBOX_SCENARIOS.values()],
        }

    @app.post("/api/sandbox/sessions", status_code=201)
    def create_sandbox_session(
        payload: CreateSessionRequest,
        request: Request,
        x_sandbox_passcode: str | None = Header(default=None, alias="X-Sandbox-Passcode"),
    ) -> dict[str, Any]:
        _guard_sandbox_request(request, x_sandbox_passcode)
        try:
            return sandbox_manager.create_session(payload.scenario_id)
        except SandboxScenarioNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/sandbox/sessions/{session_id}/messages")
    def send_sandbox_message(
        session_id: str,
        payload: SendMessageRequest,
        request: Request,
        x_sandbox_passcode: str | None = Header(default=None, alias="X-Sandbox-Passcode"),
    ) -> dict[str, Any]:
        _guard_sandbox_request(request, x_sandbox_passcode)
        try:
            return sandbox_manager.send_message(session_id, payload.message)
        except SandboxSessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/sandbox/sessions/{session_id}/reset")
    def reset_sandbox_session(
        session_id: str,
        request: Request,
        x_sandbox_passcode: str | None = Header(default=None, alias="X-Sandbox-Passcode"),
    ) -> dict[str, Any]:
        _guard_sandbox_request(request, x_sandbox_passcode)
        try:
            return sandbox_manager.reset_session(session_id)
        except SandboxSessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
