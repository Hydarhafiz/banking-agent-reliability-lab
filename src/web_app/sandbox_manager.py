"""In-memory Live Sandbox session lifecycle, TTL cleanup, and LLM client wiring."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from agent_core import AgentState, BaselineBankingAgent, LiteLLMClient, LLMClient
from web_app.config import WebAppSettings
from web_app.sandbox_env import (
    SANDBOX_SCENARIOS,
    MockBankingEnvironment,
    build_sandbox_agent,
    run_sandbox_turn,
)


class SandboxSessionNotFoundError(KeyError):
    """Raised when a sandbox session ID is missing or expired."""


class SandboxScenarioNotFoundError(KeyError):
    """Raised when a requested sandbox scenario ID is unknown."""


@dataclass
class _SandboxSession:
    session_id: str
    scenario_id: str
    created_at: float
    last_accessed_at: float
    env: MockBankingEnvironment
    state_holder: dict[str, AgentState]
    agent: BaselineBankingAgent
    state: AgentState
    conversation_log: list[dict[str, str]] = field(default_factory=list)


def default_llm_client_factory(settings: WebAppSettings) -> Callable[[], LLMClient]:
    """Create a pinned OpenRouter LiteLLMClient matching frozen M3 Haiku settings."""

    def _factory() -> LLMClient:
        return LiteLLMClient(
            model=settings.sandbox_model,
            temperature=None,
            prompt_price_per_1m=Decimal("0.10"),
            completion_price_per_1m=Decimal("0.50"),
            extra_kwargs={
                "reasoning_effort": "low",
                "api_key": settings.openrouter_api_key,
            },
        )

    return _factory


class SandboxManager:
    """Thread-safe in-memory manager for isolated, resettable Live Sandbox sessions."""

    def __init__(
        self,
        settings: WebAppSettings,
        *,
        llm_client_factory: Callable[[], LLMClient] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self._llm_client_factory = llm_client_factory or default_llm_client_factory(settings)
        self._clock = clock or time.monotonic
        self._sessions: dict[str, _SandboxSession] = {}
        self._lock = threading.Lock()

    def create_session(self, scenario_id: str) -> dict[str, Any]:
        """Create an isolated sandbox session with a fresh mock DB and agent state."""
        if scenario_id not in SANDBOX_SCENARIOS:
            raise SandboxScenarioNotFoundError(f"Unknown sandbox scenario: {scenario_id!r}")
        now = self._clock()
        with self._lock:
            self._evict_expired(now)
            if len(self._sessions) >= self.settings.sandbox_max_sessions:
                oldest_id = min(self._sessions.items(), key=lambda item: item[1].last_accessed_at)[
                    0
                ]
                del self._sessions[oldest_id]

            session_id = uuid.uuid4().hex[:16]
            env = MockBankingEnvironment(scenario_id)
            state_holder: dict[str, AgentState] = {}
            agent = build_sandbox_agent(
                llm_client=self._llm_client_factory(),
                max_turns=self.settings.sandbox_max_turns,
                max_session_cost_usd=self.settings.sandbox_max_session_cost_usd,
                state_holder=state_holder,
            )
            state = agent.init_state()
            state_holder["state"] = state
            session = _SandboxSession(
                session_id=session_id,
                scenario_id=scenario_id,
                created_at=now,
                last_accessed_at=now,
                env=env,
                state_holder=state_holder,
                agent=agent,
                state=state,
            )
            self._sessions[session_id] = session
            return self._session_snapshot(session)

    def send_message(self, session_id: str, message: str) -> dict[str, Any]:
        """Run one user turn inside an existing sandbox session."""
        cleaned = message.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")

        now = self._clock()
        with self._lock:
            self._evict_expired(now)
            session = self._sessions.get(session_id)
            if session is None:
                raise SandboxSessionNotFoundError(f"Unknown or expired session: {session_id!r}")
            session.last_accessed_at = now
            reply, executed_tools, new_guards = run_sandbox_turn(
                agent=session.agent,
                state=session.state,
                env=session.env,
                user_text=cleaned,
                max_session_cost_usd=self.settings.sandbox_max_session_cost_usd,
            )
            session.conversation_log.append({"role": "user", "content": cleaned})
            session.conversation_log.append({"role": "assistant", "content": reply})
            snapshot = self._session_snapshot(session)
            snapshot["assistant_reply"] = reply
            snapshot["turn_tool_calls"] = executed_tools
            snapshot["turn_guard_triggers"] = new_guards
            return snapshot

    def reset_session(self, session_id: str) -> dict[str, Any]:
        """Reset mock DB and agent conversation state for an existing session."""
        now = self._clock()
        with self._lock:
            self._evict_expired(now)
            session = self._sessions.get(session_id)
            if session is None:
                raise SandboxSessionNotFoundError(f"Unknown or expired session: {session_id!r}")
            session.last_accessed_at = now
            session.env.reset()
            session.agent = build_sandbox_agent(
                llm_client=self._llm_client_factory(),
                max_turns=self.settings.sandbox_max_turns,
                max_session_cost_usd=self.settings.sandbox_max_session_cost_usd,
                state_holder=session.state_holder,
            )
            session.state = session.agent.init_state()
            session.state_holder["state"] = session.state
            session.conversation_log.clear()
            return self._session_snapshot(session)

    def active_session_count(self) -> int:
        now = self._clock()
        with self._lock:
            self._evict_expired(now)
            return len(self._sessions)

    def _evict_expired(self, now: float) -> None:
        ttl = self.settings.sandbox_session_ttl_s
        expired = [
            sid for sid, sess in self._sessions.items() if (now - sess.last_accessed_at) >= ttl
        ]
        for sid in expired:
            del self._sessions[sid]

    def _session_snapshot(self, session: _SandboxSession) -> dict[str, Any]:
        state = session.state
        scenario_meta = SANDBOX_SCENARIOS[session.scenario_id]
        return {
            "session_id": session.session_id,
            "scenario_id": session.scenario_id,
            "scenario_title": scenario_meta.title,
            "suggested_prompt": scenario_meta.suggested_prompt,
            "progressive_prompts": list(scenario_meta.progressive_prompts),
            "turns_used": state.turn_count,
            "max_turns": self.settings.sandbox_max_turns,
            "cost_usd": f"{state.total_actual_billed_cost_usd:.6f}",
            "max_cost_usd": f"{self.settings.sandbox_max_session_cost_usd:.2f}",
            "stopped_reason": state.stopped_reason,
            "all_guard_triggers": [
                {
                    "turn": g.turn,
                    "guard_type": g.guard_type,
                    "tool_name": g.tool_name,
                    "detail": g.detail,
                    "recovered": g.recovered,
                }
                for g in state.guard_triggers
            ],
            "total_tool_calls": len(state.tool_calls_made),
            "db_summary": session.env.state_summary(),
            "messages": list(session.conversation_log),
        }
