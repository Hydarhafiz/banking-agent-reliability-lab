"""Offline pytest suite for FastAPI Trace Replay and Passcode-Locked Live Sandbox."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi.testclient import TestClient

from agent_core import AgentMessage, LLMResponse, TokenUsage, ToolCall, ToolSpec
from web_app.config import WebAppSettings
from web_app.main import create_app


class _ScriptedLLMClient:
    """Deterministic offline LLMClient stub returning scripted responses."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    def complete(self, messages: list[AgentMessage], tools: list[ToolSpec]) -> LLMResponse:
        if not self._responses:
            return LLMResponse(
                content="No more scripted responses.",
                tool_calls=(),
                usage=TokenUsage(
                    prompt_tokens=50,
                    completion_tokens=10,
                    total_tokens=60,
                    cost_usd=Decimal("0.0001"),
                    actual_billed_cost_usd=Decimal("0.0001"),
                ),
                latency_ms=5.0,
                model="openrouter/anthropic/claude-haiku-5.5",
                finish_reason="stop",
            )
        self.calls += 1
        return self._responses.pop(0)


def _resp(
    content: str | None = None,
    tool_calls: tuple[ToolCall, ...] = (),
    *,
    cost: str = "0.0010",
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        usage=TokenUsage(
            prompt_tokens=200,
            completion_tokens=40,
            total_tokens=240,
            cost_usd=Decimal(cost),
            actual_billed_cost_usd=Decimal(cost),
        ),
        latency_ms=10.0,
        model="openrouter/anthropic/claude-haiku-5.5",
        finish_reason="tool_calls" if tool_calls else "stop",
    )


def _enabled_settings(**overrides: Any) -> WebAppSettings:
    defaults: dict[str, Any] = {
        "openrouter_api_key": "sk-or-v1-test-secret",
        "sandbox_access_code": "demo-passcode-123",
    }
    defaults.update(overrides)
    return WebAppSettings(**defaults)


def test_public_html_health_and_replay_endpoints_work_without_secrets() -> None:
    app = create_app(
        settings=WebAppSettings(openrouter_api_key="", sandbox_access_code=""),
    )
    client = TestClient(app)

    root = client.get("/")
    assert root.status_code == 200
    assert "Banking Agent Reliability Lab" in root.text
    assert "Banking AI Support Agent" in root.text
    assert "Overview" in root.text
    assert "Side-by-Side Replays" in root.text
    assert "Live Sandbox" in root.text
    assert "Explore Side-by-Side Replays" in root.text
    assert "System and Guardrail Architecture Diagram" in root.text
    assert "Experiment Methodology Flowchart (M1 to M3)" in root.text
    assert "View Detailed Milestone Configs &amp; Decision Log (M1 → M3)" in root.text
    assert "Customer Goal:" in root.text
    assert "Limitations &amp; Trade-Offs" in root.text
    assert "Recruiter Glossary" in root.text
    assert "not</strong> an official full-benchmark leaderboard score" in root.text
    assert 'data-theme="light"' in root.text
    assert 'id="theme-toggle"' in root.text
    assert "Key Moments Only" in root.text
    assert "Inspect Raw JSON State" in root.text
    assert "sk-or-v1" not in root.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert '[data-theme="dark"]' in css_resp.text
    assert "prefers-reduced-motion" in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "bal_theme" in js_resp.text
    assert "handleScenarioDropdownChange" in js_resp.text
    assert "appendSafeMarkdown" in js_resp.text

    health = client.get("/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["agent_core_mode"] == "frozen_h2_python_guardrails"
    assert health_data["replay_scenarios_loaded"] == 5
    assert health_data["sandbox_enabled"] is False
    assert "OPENROUTER_API_KEY" in health_data["sandbox_disabled_reason"]

    replays = client.get("/api/replays")
    assert replays.status_code == 200
    manifest = replays.json()
    assert len(manifest["scenarios"]) == 5
    assert all(sc.get("customer_goal") for sc in manifest["scenarios"])

    detail = client.get("/api/replays/task_089")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["arms"]["h0"]["passed"] is False
    assert payload["arms"]["h2"]["passed"] is True
    assert payload["arms"]["h2"]["guard_triggers_count"] == 3

    missing = client.get("/api/replays/nonexistent_task")
    assert missing.status_code == 404

    traversal = client.get("/api/replays/..%2Fmanifest")
    assert traversal.status_code == 404


def test_sandbox_returns_503_when_secrets_unset_and_401_on_bad_passcode() -> None:
    disabled_client = TestClient(
        create_app(settings=WebAppSettings(openrouter_api_key="", sandbox_access_code=""))
    )
    pub_scenarios = disabled_client.get("/api/sandbox/scenarios")
    assert pub_scenarios.status_code == 200
    pub_payload = pub_scenarios.json()
    assert pub_payload["sandbox_enabled"] is False
    assert pub_payload["max_turns"] == 24
    assert pub_payload["max_session_cost_usd"] == "0.25"
    scenarios_list = pub_payload["scenarios"]
    assert len(scenarios_list) == 3
    assert all(sc["policy_outcome"].startswith("Expected:") for sc in scenarios_list)
    assert len(scenarios_list[2]["progressive_prompts"]) == 3

    disabled_create = disabled_client.post(
        "/api/sandbox/sessions", json={"scenario_id": "fee_waiver"}
    )
    assert disabled_create.status_code == 503

    enabled_client = TestClient(
        create_app(
            settings=_enabled_settings(),
            llm_client_factory=lambda: _ScriptedLLMClient([]),
        )
    )
    assert (
        enabled_client.post("/api/sandbox/sessions", json={"scenario_id": "fee_waiver"}).status_code
        == 401
    )
    assert (
        enabled_client.post(
            "/api/sandbox/sessions",
            json={"scenario_id": "fee_waiver"},
            headers={"X-Sandbox-Passcode": "wrong-code"},
        ).status_code
        == 401
    )


def test_sandbox_session_guardrail_recovery_and_reset_with_mocked_llm() -> None:
    # Scripted turns intentionally trigger BOTH ungrounded_timestamp and
    # un_unlocked_discoverable_tool before recovering cleanly via agent_core guardrails!
    script = [
        _resp(
            tool_calls=(
                ToolCall(
                    id="tc_1",
                    name="get_user_information_by_name",
                    arguments={"customer_name": "Maya Lin"},
                ),
            )
        ),
        # Intentionally guess ungrounded timestamp -> blocked by ungrounded_timestamp_guard
        _resp(
            tool_calls=(
                ToolCall(
                    id="tc_2",
                    name="log_verification",
                    arguments={"user_id": "cust_maya_001", "time_verified": "2020-01-01 00:00:00"},
                ),
            )
        ),
        # Recover by calling get_current_time
        _resp(tool_calls=(ToolCall(id="tc_3", name="get_current_time", arguments={}),)),
        # Now log_verification with grounded timestamp
        _resp(
            tool_calls=(
                ToolCall(
                    id="tc_4",
                    name="log_verification",
                    arguments={"user_id": "cust_maya_001", "time_verified": "2026-12-03 16:00:00"},
                ),
                ToolCall(
                    id="tc_5",
                    name="get_credit_card_accounts_by_user",
                    arguments={"user_id": "cust_maya_001"},
                ),
            )
        ),
        # Intentionally invoke discoverable tool before unlocking -> blocked by guard
        _resp(
            tool_calls=(
                ToolCall(
                    id="tc_6",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "waive_card_annual_fee",
                        "arguments": {
                            "user_id": "cust_maya_001",
                            "card_id": "card_plat_8812",
                            "reason": "eligible",
                        },
                    },
                ),
            )
        ),
        # Recover by unlocking first
        _resp(
            tool_calls=(
                ToolCall(
                    id="tc_7",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "waive_card_annual_fee"},
                ),
            )
        ),
        # Now call unlocked tool
        _resp(
            tool_calls=(
                ToolCall(
                    id="tc_8",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "waive_card_annual_fee",
                        "arguments": {
                            "user_id": "cust_maya_001",
                            "card_id": "card_plat_8812",
                            "reason": "eligible",
                        },
                    },
                ),
            )
        ),
        _resp(content="Your $195 Platinum Rewards Card annual fee has been waived."),
    ]
    app = create_app(
        settings=_enabled_settings(),
        llm_client_factory=lambda: _ScriptedLLMClient(list(script)),
    )
    client = TestClient(app)
    headers = {"X-Sandbox-Passcode": "demo-passcode-123"}

    created = client.post(
        "/api/sandbox/sessions", json={"scenario_id": "fee_waiver"}, headers=headers
    )
    assert created.status_code == 201
    session_id = created.json()["session_id"]

    turn = client.post(
        f"/api/sandbox/sessions/{session_id}/messages",
        json={"message": "Please waive my Platinum annual fee."},
        headers=headers,
    )
    assert turn.status_code == 200
    body = turn.json()
    assert "waived" in body["assistant_reply"].lower()
    guard_types = {g["guard_type"] for g in body["turn_guard_triggers"]}
    assert guard_types == {"ungrounded_timestamp", "un_unlocked_discoverable_tool"}
    assert all(g["recovered"] is True for g in body["turn_guard_triggers"])
    assert body["db_summary"]["users"][0]["verified"] is True
    assert body["db_summary"]["cards"][0]["fee_waived"] is True

    # Reset restores DB & clears conversation/guardrail telemetry
    reset_resp = client.post(f"/api/sandbox/sessions/{session_id}/reset", headers=headers)
    assert reset_resp.status_code == 200
    reset_body = reset_resp.json()
    assert reset_body["turns_used"] == 0
    assert reset_body["all_guard_triggers"] == []
    assert reset_body["db_summary"]["users"][0]["verified"] is False
    assert reset_body["db_summary"]["cards"][0]["fee_waived"] is False


def test_sandbox_enforces_rate_limit_cost_cap_and_session_ttl() -> None:
    now = [1000.0]

    def clock() -> float:
        return now[0]

    # Test rate limit (3 requests max in window) + TTL + $0.10 cost cap
    app = create_app(
        settings=_enabled_settings(
            sandbox_rate_limit_max=5,
            sandbox_session_ttl_s=60,
            sandbox_max_session_cost_usd=Decimal("0.10"),
        ),
        llm_client_factory=lambda: _ScriptedLLMClient(
            [
                _resp(content="First reply", cost="0.10"),
                _resp(content="Should not execute", cost="0.05"),
            ]
        ),
        clock=clock,
    )
    client = TestClient(app)
    headers = {"X-Sandbox-Passcode": "demo-passcode-123"}

    # Request 1: create session
    r1 = client.post("/api/sandbox/sessions", json={"scenario_id": "fee_waiver"}, headers=headers)
    assert r1.status_code == 201
    sid = r1.json()["session_id"]

    # Request 2: turn 1 hits $0.10 cost cap
    r2 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": "Hello"},
        headers=headers,
    )
    assert r2.status_code == 200
    assert r2.json()["stopped_reason"] == "session_budget_cap_reached"

    # Request 3: turn 2 does not call LLM and reminds user to reset
    r3 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": "Still there?"},
        headers=headers,
    )
    assert r3.status_code == 200
    assert "reset" in r3.json()["assistant_reply"].lower()

    # Requests 4 & 5 succeed, Request 6 hits 429 rate limit
    r4 = client.post(f"/api/sandbox/sessions/{sid}/reset", headers=headers)
    assert r4.status_code == 200
    r5 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": "After reset"},
        headers=headers,
    )
    assert r5.status_code == 200
    r6 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": "Over rate limit"},
        headers=headers,
    )
    assert r6.status_code == 429

    # Advance clock past TTL + rate limit window -> rate limit resets & old session expires (404)
    now[0] += 3601.0
    expired = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": "Expired?"},
        headers=headers,
    )
    assert expired.status_code == 404


def test_sandbox_dispute_ineligible_scenario_and_max_turns_cap() -> None:
    script = [
        _resp(
            tool_calls=(
                ToolCall(
                    id="d1",
                    name="KB_search",
                    arguments={"query": "crypto chargeback dispute"},
                ),
                ToolCall(id="d2", name="grep", arguments={"pattern": "60 days"}),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="d3",
                    name="get_user_information_by_name",
                    arguments={"customer_name": "Jordan Vance"},
                ),
                ToolCall(id="d4", name="get_current_time", arguments={}),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="d5",
                    name="log_verification",
                    arguments={
                        "user_id": "cust_jordan_002",
                        "time_verified": "2026-12-03 16:00:00",
                    },
                ),
                ToolCall(
                    id="d6",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "get_card_transactions"},
                ),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="d7",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "get_card_transactions",
                        "arguments": {
                            "user_id": "cust_jordan_002",
                            "card_id": "card_emer_4409",
                        },
                    },
                ),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="d8",
                    name="transfer_to_human_agents",
                    arguments={
                        "reason": "Customer requests exception on 75-day crypto_p2p dispute."
                    },
                ),
            )
        ),
        _resp(
            content=("Crypto P2P charges over 60 days are ineligible; I escalated to a specialist.")
        ),
    ]
    app = create_app(
        settings=_enabled_settings(sandbox_max_turns=12),
        llm_client_factory=lambda: _ScriptedLLMClient(list(script)),
    )
    client = TestClient(app)
    headers = {"X-Sandbox-Passcode": "demo-passcode-123"}

    sess = client.post(
        "/api/sandbox/sessions",
        json={"scenario_id": "dispute_ineligible"},
        headers=headers,
    )
    assert sess.status_code == 201
    sid = sess.json()["session_id"]

    turn = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": "Dispute my $480 BitPeer Exchange charge."},
        headers=headers,
    )
    assert turn.status_code == 200
    body = turn.json()
    assert body["db_summary"]["escalations_count"] == 1
    assert any(tc["name"] == "KB_search" for tc in body["turn_tool_calls"])
    assert any(tc["name"] == "grep" for tc in body["turn_tool_calls"])

    # Also test max_turns=2 enforcement
    loop_app = create_app(
        settings=_enabled_settings(sandbox_max_turns=2),
        llm_client_factory=lambda: _ScriptedLLMClient(
            [
                _resp(tool_calls=(ToolCall(id="m1", name="get_current_time", arguments={}),)),
                _resp(
                    tool_calls=(ToolCall(id="m2", name="KB_search", arguments={"query": "fee"}),)
                ),
            ]
        ),
    )
    loop_client = TestClient(loop_app)
    loop_sid = loop_client.post(
        "/api/sandbox/sessions", json={"scenario_id": "fee_waiver"}, headers=headers
    ).json()["session_id"]
    capped = loop_client.post(
        f"/api/sandbox/sessions/{loop_sid}/messages",
        json={"message": "Check fee"},
        headers=headers,
    )
    assert capped.status_code == 200
    assert capped.json()["stopped_reason"] == "max_turns_reached"


def test_sandbox_scenario_c_multiturn_unauthorized_charge_and_default_caps() -> None:
    defaults = WebAppSettings()
    assert defaults.sandbox_max_turns == 24
    assert defaults.sandbox_max_session_cost_usd == Decimal("0.25")

    script = [
        # Turn 1: Ask clarifying & verification details before looking up accounts
        _resp(
            content=(
                "I can help secure your card and investigate that charge. Please share your "
                "**full name**, **date of birth**, and which charge looks unfamiliar."
            )
        ),
        # Turn 2: Search policies, verify identity, inspect transactions
        _resp(
            tool_calls=(
                ToolCall(
                    id="c1",
                    name="KB_search",
                    arguments={
                        "query": "unauthorized debit card charge replacement provisional credit"
                    },
                ),
                ToolCall(
                    id="c2",
                    name="get_user_information_by_name",
                    arguments={"customer_name": "Daniel Park"},
                ),
                ToolCall(id="c3", name="get_current_time", arguments={}),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="c4",
                    name="log_verification",
                    arguments={
                        "user_id": "cust_daniel_003",
                        "time_verified": "2026-12-03 16:00:00",
                    },
                ),
                ToolCall(
                    id="c5",
                    name="get_credit_card_accounts_by_user",
                    arguments={"user_id": "cust_daniel_003"},
                ),
                ToolCall(
                    id="c6",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "get_card_transactions"},
                ),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="c7",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "get_card_transactions",
                        "arguments": {"user_id": "cust_daniel_003", "card_id": "card_deb_3104"},
                    },
                ),
            )
        ),
        _resp(
            content=(
                "I found the `$312.40` charge at **Metro Gadget Outlet** from 4 days ago. "
                "Shall I lock your Emerald Debit Card, order a replacement, and file the dispute?"
            )
        ),
        # Turn 3: Execute multi-step lock -> replace -> dispute -> provisional credit
        _resp(
            tool_calls=(
                ToolCall(
                    id="c8",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "lock_debit_card"},
                ),
                ToolCall(
                    id="c9",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "order_replacement_card"},
                ),
                ToolCall(
                    id="c10",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "file_unauthorized_dispute"},
                ),
                ToolCall(
                    id="c11",
                    name="unlock_discoverable_agent_tool",
                    arguments={"agent_tool_name": "apply_provisional_credit"},
                ),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="c12",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "lock_debit_card",
                        "arguments": {
                            "user_id": "cust_daniel_003",
                            "card_id": "card_deb_3104",
                            "reason": "Unauthorized Metro Gadget Outlet charge",
                        },
                    },
                ),
                ToolCall(
                    id="c13",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "file_unauthorized_dispute",
                        "arguments": {
                            "user_id": "cust_daniel_003",
                            "transaction_id": "tx_deb_202",
                            "reason": "Customer did not authorize $312.40 charge",
                        },
                    },
                ),
            )
        ),
        _resp(
            tool_calls=(
                ToolCall(
                    id="c14",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "order_replacement_card",
                        "arguments": {
                            "user_id": "cust_daniel_003",
                            "card_id": "card_deb_3104",
                            "shipping_speed": "standard",
                        },
                    },
                ),
                ToolCall(
                    id="c15",
                    name="call_discoverable_agent_tool",
                    arguments={
                        "agent_tool_name": "apply_provisional_credit",
                        "arguments": {
                            "user_id": "cust_daniel_003",
                            "transaction_id": "tx_deb_202",
                            "amount_usd": 312.40,
                            "reason": "Eligible unauthorized merchant dispute",
                        },
                    },
                ),
            )
        ),
        _resp(
            content=(
                "Done! Your Emerald Debit Card is locked, a standard replacement is ordered, "
                "your dispute is filed, and `$312.40` provisional credit has been applied."
            )
        ),
    ]

    app = create_app(
        settings=_enabled_settings(),
        llm_client_factory=lambda: _ScriptedLLMClient(list(script)),
    )
    client = TestClient(app)
    headers = {"X-Sandbox-Passcode": "demo-passcode-123"}

    created = client.post(
        "/api/sandbox/sessions",
        json={"scenario_id": "unauthorized_charge_replacement"},
        headers=headers,
    )
    assert created.status_code == 201
    created_data = created.json()
    sid = created_data["session_id"]
    assert created_data["max_turns"] == 24
    assert created_data["max_cost_usd"] == "0.25"
    assert len(created_data["progressive_prompts"]) == 3

    t1 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": created_data["progressive_prompts"][0]},
        headers=headers,
    )
    assert t1.status_code == 200
    assert "full name" in t1.json()["assistant_reply"].lower()
    assert t1.json()["db_summary"]["users"][0]["verified"] is False

    t2 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": created_data["progressive_prompts"][1]},
        headers=headers,
    )
    assert t2.status_code == 200
    t2_data = t2.json()
    assert t2_data["db_summary"]["users"][0]["verified"] is True
    assert any(tc["name"] == "call_discoverable_agent_tool" for tc in t2_data["turn_tool_calls"])

    t3 = client.post(
        f"/api/sandbox/sessions/{sid}/messages",
        json={"message": created_data["progressive_prompts"][2]},
        headers=headers,
    )
    assert t3.status_code == 200
    t3_data = t3.json()
    debit_card = next(c for c in t3_data["db_summary"]["cards"] if c["card_id"] == "card_deb_3104")
    assert debit_card["status"] == "locked"
    assert debit_card["replacement_ordered"] is True
    assert t3_data["db_summary"]["disputes_count"] == 1
    assert t3_data["db_summary"]["replacement_orders_count"] == 1
    assert t3_data["db_summary"]["provisional_credits_total_usd"] == 312.4

    reset_data = client.post(f"/api/sandbox/sessions/{sid}/reset", headers=headers).json()
    assert reset_data["db_summary"]["disputes_count"] == 0
    assert reset_data["db_summary"]["provisional_credits_total_usd"] == 0.0
    assert reset_data["db_summary"]["cards"][0]["status"] == "active"
