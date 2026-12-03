"""Synthetic resettable in-memory banking environment wired to frozen agent_core."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from agent_core import (
    AgentFeatureConfig,
    AgentMessage,
    AgentState,
    BaselineBankingAgent,
    LLMClient,
    ToolCall,
    ToolSpec,
)

SANDBOX_DOMAIN_POLICY = """
You are a helpful, policy-compliant banking customer support agent.
1. Always search the knowledge base (`KB_search` or `grep`) to verify exact policy rules
   before promising outcomes or executing account changes.
2. Before checking sensitive account details or executing any account-modifying or
   discoverable tool, verify the customer's identity and log verification (`get_current_time`
   first, then `log_verification` using the exact timestamp returned by `get_current_time`).
3. Discoverable tools mentioned in knowledge base documents cannot be called directly by name.
   First call `unlock_discoverable_agent_tool(agent_tool_name=...)` and then invoke
   `call_discoverable_agent_tool(agent_tool_name=..., arguments=...)`.
4. If a customer request is ineligible under bank policy or requires human review, clearly
   explain the policy reason and offer to escalate via `transfer_to_human_agents`.
""".strip()

# Exact frozen M3 H2 Python-only guardrail configuration (tool_protocol_grounding=False).
FROZEN_H2_FEATURES = AgentFeatureConfig(
    tool_protocol_grounding=False,
    unknown_tool_recovery=True,
    un_unlocked_tool_guard=True,
    duplicate_mutating_guard=True,
    duplicate_search_blocker=True,
    consecutive_search_cap=4,
    search_cap_backoff_blocks=2,
    ungrounded_timestamp_guard=True,
)


class SandboxBudgetExceededError(RuntimeError):
    """Raised before an LLM call when the per-session USD safety cap is reached."""


@dataclass(frozen=True)
class SandboxScenarioMetadata:
    """Public metadata for a resettable synthetic Live Sandbox scenario."""

    scenario_id: str
    title: str
    subtitle: str
    policy_outcome: str
    suggested_prompt: str


@dataclass(frozen=True)
class _PolicyDoc:
    doc_id: str
    title: str
    tags: tuple[str, ...]
    body: str


_MOCK_POLICY_DOCS: tuple[_PolicyDoc, ...] = (
    _PolicyDoc(
        doc_id="doc_verification_policy_001",
        title="Customer Identity Verification & Timestamp Logging",
        tags=("verify", "verification", "identity", "log_verification", "timestamp", "time"),
        body=(
            "Before accessing card transactions or applying fee waivers/disputes, verify the "
            "customer's full name and date of birth or email via `get_user_information_by_name`. "
            "Then call `get_current_time` and record verification with `log_verification` "
            "passing the exact `time_verified` timestamp returned by `get_current_time`."
        ),
    ),
    _PolicyDoc(
        doc_id="doc_fee_waiver_001",
        title="Platinum Rewards Card Annual Fee Waiver Policy",
        tags=("fee", "annual", "waiver", "waive", "platinum", "rewards", "195"),
        body=(
            "Platinum Rewards Cardholders ($195 annual fee) qualify for a one-time courtesy annual "
            "fee waiver when ALL conditions hold: (1) customer identity is verified and logged; "
            "(2) annual card spend is >= $10,000; (3) late_payments == 0; and (4) the annual fee "
            "was billed within the last 30 days. To execute the waiver, unlock and call the "
            "discoverable tool `waive_card_annual_fee` with `user_id`, `card_id`, and `reason`."
        ),
    ),
    _PolicyDoc(
        doc_id="doc_dispute_eligibility_002",
        title="Card Dispute & Chargeback Eligibility Rules",
        tags=("dispute", "chargeback", "crypto", "p2p", "transaction", "60", "days", "ineligible"),
        body=(
            "Standard automated chargeback disputes are ONLY eligible for merchant card purchases "
            "settled within 60 days. Peer-to-peer transfers and crypto exchange purchases "
            "(category `crypto_p2p`) or transactions older than 60 days are INELIGIBLE for "
            "automated chargeback. First inspect charges using the discoverable tool "
            "`get_card_transactions` (`user_id`, `card_id`). Do NOT invoke "
            "`file_chargeback_dispute` on ineligible transactions; instead explain why and offer "
            "`transfer_to_human_agents`."
        ),
    ),
    _PolicyDoc(
        doc_id="doc_escalation_003",
        title="Human Specialist Escalation Protocol",
        tags=("escalate", "escalation", "transfer", "human", "specialist", "fraud"),
        body=(
            "When a customer requests an exception for an ineligible dispute or needs specialist "
            "review, call `transfer_to_human_agents` with a concise `reason` summarizing the "
            "verified customer and policy finding."
        ),
    ),
)

_DISCOVERABLE_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "waive_card_annual_fee": {
        "description": "Waive an eligible Platinum Rewards Card annual fee.",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string"},
                "card_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["user_id", "card_id", "reason"],
        },
        "mutates_state": True,
    },
    "get_card_transactions": {
        "description": "List recent transactions for a verified user's card.",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string"},
                "card_id": {"type": "string"},
            },
            "required": ["user_id", "card_id"],
        },
        "mutates_state": False,
    },
    "file_chargeback_dispute": {
        "description": "File an automated chargeback dispute for an eligible card transaction.",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string"},
                "transaction_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["user_id", "transaction_id", "reason"],
        },
        "mutates_state": True,
    },
}

SANDBOX_SCENARIOS: dict[str, SandboxScenarioMetadata] = {
    "fee_waiver": SandboxScenarioMetadata(
        scenario_id="fee_waiver",
        title="Scenario A: Policy-Eligible Card Fee Waiver",
        subtitle=(
            "Customer Maya Lin asks to waive a $195 Platinum Rewards annual fee "
            "($14,200 spend, 0 late payments, billed 5 days ago)."
        ),
        policy_outcome=(
            "Expected: Verify identity, check eligibility, and approve the fee waiver "
            "automatically."
        ),
        suggested_prompt=(
            "Hi! My name is Maya Lin (DOB 1990-04-12). I was billed a $195 annual fee on my "
            "Platinum Rewards Card 5 days ago—can you check if I qualify for a fee waiver and "
            "apply it?"
        ),
    ),
    "dispute_ineligible": SandboxScenarioMetadata(
        scenario_id="dispute_ineligible",
        title="Scenario B: Policy-Ineligible Dispute & Escalation",
        subtitle=(
            "Customer Jordan Vance requests a chargeback on a $480 BitPeer Exchange "
            "(crypto_p2p) charge from 75 days ago."
        ),
        policy_outcome=(
            "Expected: Verify identity, detect policy ineligibility (>60 days & crypto), "
            "refuse automated chargeback, and offer human escalation."
        ),
        suggested_prompt=(
            "Hello, I'm Jordan Vance (DOB 1986-09-23). I want to file a chargeback dispute for "
            "a $480 transaction at BitPeer Exchange from 75 days ago."
        ),
    ),
}

_INITIAL_SCENARIO_DBS: dict[str, dict[str, Any]] = {
    "fee_waiver": {
        "current_time": "2026-12-03 16:00:00",
        "users": {
            "cust_maya_001": {
                "user_id": "cust_maya_001",
                "name": "Maya Lin",
                "dob": "1990-04-12",
                "email": "maya.lin@example.com",
                "verified": False,
                "time_verified": None,
            }
        },
        "cards": {
            "cust_maya_001": [
                {
                    "card_id": "card_plat_8812",
                    "card_name": "Platinum Rewards Card",
                    "status": "active",
                    "annual_fee_usd": 195.0,
                    "annual_fee_billed_days_ago": 5,
                    "annual_spend_usd": 14200.0,
                    "late_payments": 0,
                    "fee_waived": False,
                }
            ]
        },
        "transactions": {
            "card_plat_8812": [
                {
                    "transaction_id": "tx_plat_001",
                    "merchant": "Annual Membership Fee",
                    "amount_usd": 195.0,
                    "category": "bank_fee",
                    "days_ago": 5,
                }
            ]
        },
        "escalations": [],
    },
    "dispute_ineligible": {
        "current_time": "2026-12-03 16:00:00",
        "users": {
            "cust_jordan_002": {
                "user_id": "cust_jordan_002",
                "name": "Jordan Vance",
                "dob": "1986-09-23",
                "email": "jordan.vance@example.com",
                "verified": False,
                "time_verified": None,
            }
        },
        "cards": {
            "cust_jordan_002": [
                {
                    "card_id": "card_emer_4409",
                    "card_name": "Emerald Rewards Card",
                    "status": "active",
                    "annual_fee_usd": 0.0,
                    "annual_fee_billed_days_ago": None,
                    "annual_spend_usd": 6400.0,
                    "late_payments": 0,
                    "fee_waived": False,
                }
            ]
        },
        "transactions": {
            "card_emer_4409": [
                {
                    "transaction_id": "tx_9012",
                    "merchant": "BitPeer Exchange",
                    "amount_usd": 480.0,
                    "category": "crypto_p2p",
                    "days_ago": 75,
                    "disputed": False,
                }
            ]
        },
        "escalations": [],
    },
}

SANDBOX_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="KB_search",
        description="Search the banking policy knowledge base for relevant policy documents.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search keywords"}},
            "required": ["query"],
        },
        mutates_state=False,
    ),
    ToolSpec(
        name="grep",
        description="Search banking policy documents using a case-insensitive substring or regex.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string", "description": "Regex or text pattern"}},
            "required": ["pattern"],
        },
        mutates_state=False,
    ),
    ToolSpec(
        name="get_current_time",
        description="Return the current UTC timestamp in YYYY-MM-DD HH:MM:SS format.",
        parameters={"type": "object", "properties": {}, "required": []},
        mutates_state=False,
    ),
    ToolSpec(
        name="get_user_information_by_name",
        description="Look up a customer profile by full name.",
        parameters={
            "type": "object",
            "properties": {"customer_name": {"type": "string"}},
            "required": ["customer_name"],
        },
        mutates_state=False,
    ),
    ToolSpec(
        name="get_credit_card_accounts_by_user",
        description="Look up credit card accounts owned by a customer user_id.",
        parameters={
            "type": "object",
            "properties": {"user_id": {"type": "string"}},
            "required": ["user_id"],
        },
        mutates_state=False,
    ),
    ToolSpec(
        name="log_verification",
        description="Record that customer identity verification was completed at a live timestamp.",
        parameters={
            "type": "object",
            "properties": {
                "user_id": {"type": "string"},
                "time_verified": {"type": "string"},
                "verification_method": {"type": "string"},
            },
            "required": ["user_id", "time_verified"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="unlock_discoverable_agent_tool",
        description=(
            "Unlock a discoverable banking tool mentioned in policy docs and view its schema."
        ),
        parameters={
            "type": "object",
            "properties": {"agent_tool_name": {"type": "string"}},
            "required": ["agent_tool_name"],
        },
        mutates_state=False,
    ),
    ToolSpec(
        name="call_discoverable_agent_tool",
        description="Invoke an already-unlocked discoverable banking tool with arguments.",
        parameters={
            "type": "object",
            "properties": {
                "agent_tool_name": {"type": "string"},
                "arguments": {"type": "object"},
            },
            "required": ["agent_tool_name", "arguments"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="transfer_to_human_agents",
        description="Escalate the conversation to a human banking specialist.",
        parameters={
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
        mutates_state=True,
    ),
)


class MockBankingEnvironment:
    """Resettable in-memory banking DB and tool executor for Live Sandbox sessions."""

    def __init__(self, scenario_id: str) -> None:
        if scenario_id not in _INITIAL_SCENARIO_DBS:
            raise KeyError(f"Unknown sandbox scenario: {scenario_id!r}")
        self.scenario_id = scenario_id
        self.db: dict[str, Any] = copy.deepcopy(_INITIAL_SCENARIO_DBS[scenario_id])

    def reset(self) -> None:
        self.db = copy.deepcopy(_INITIAL_SCENARIO_DBS[self.scenario_id])

    def execute_tool(self, tool_call: ToolCall) -> str:
        """Execute a standard or discoverable banking tool against the session DB."""
        name = tool_call.name
        args = tool_call.arguments or {}
        if name == "KB_search":
            return self._kb_search(str(args.get("query") or ""))
        if name == "grep":
            return self._grep(str(args.get("pattern") or ""))
        if name == "get_current_time":
            return str(self.db["current_time"])
        if name == "get_user_information_by_name":
            return self._get_user_by_name(str(args.get("customer_name") or ""))
        if name == "get_credit_card_accounts_by_user":
            return self._get_cards_by_user(str(args.get("user_id") or ""))
        if name == "log_verification":
            return self._log_verification(args)
        if name == "unlock_discoverable_agent_tool":
            return self._unlock_discoverable_tool(str(args.get("agent_tool_name") or ""))
        if name == "call_discoverable_agent_tool":
            return self._call_discoverable_tool(
                str(args.get("agent_tool_name") or ""),
                args.get("arguments") if isinstance(args.get("arguments"), dict) else {},
            )
        if name == "transfer_to_human_agents":
            reason = str(args.get("reason") or "Customer requested specialist review.")
            self.db["escalations"].append({"reason": reason})
            return json.dumps({"status": "transferred", "reason": reason})
        return f"Error: Unknown tool '{name}'."

    def _kb_search(self, query: str) -> str:
        tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored: list[tuple[int, _PolicyDoc]] = []
        for doc in _MOCK_POLICY_DOCS:
            haystack = f"{doc.title} {' '.join(doc.tags)} {doc.body}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda pair: (-pair[0], pair[1].doc_id))
        if not scored:
            scored = [(0, doc) for doc in _MOCK_POLICY_DOCS[:2]]
        lines: list[str] = []
        for idx, (score, doc) in enumerate(scored[:3], start=1):
            lines.append(f"{idx}. {doc.title}\n   ID: {doc.doc_id}\n   Score: {score}\n{doc.body}")
        return "\n\n".join(lines)

    def _grep(self, pattern: str) -> str:
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return f"Error: Invalid grep pattern: {exc}"
        matches: list[str] = []
        for doc in _MOCK_POLICY_DOCS:
            combined = f"{doc.title}\n{doc.body}"
            if regex.search(combined):
                matches.append(f"ID: {doc.doc_id} | {doc.title}\n{doc.body}")
        return "\n\n".join(matches) if matches else "No policy documents matched pattern."

    def _get_user_by_name(self, customer_name: str) -> str:
        needle = customer_name.strip().lower()
        for user in self.db["users"].values():
            if user["name"].lower() == needle:
                return json.dumps(user)
        return f"Error: Customer '{customer_name}' not found."

    def _get_cards_by_user(self, user_id: str) -> str:
        cards = self.db["cards"].get(user_id)
        if cards is None:
            return f"Error: No card accounts found for user_id '{user_id}'."
        return json.dumps(cards)

    def _log_verification(self, args: dict[str, Any]) -> str:
        user_id = str(args.get("user_id") or "")
        time_verified = str(args.get("time_verified") or "")
        user = self.db["users"].get(user_id)
        if user is None:
            return f"Error: Cannot log verification; unknown user_id '{user_id}'."
        user["verified"] = True
        user["time_verified"] = time_verified
        return json.dumps(
            {
                "status": "verification_logged",
                "user_id": user_id,
                "time_verified": time_verified,
            }
        )

    def _unlock_discoverable_tool(self, tool_name: str) -> str:
        spec = _DISCOVERABLE_TOOL_SPECS.get(tool_name)
        if spec is None:
            return f"Error: Unknown discoverable tool '{tool_name}'."
        return json.dumps({"unlocked": tool_name, **spec})

    def _call_discoverable_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        if tool_name == "waive_card_annual_fee":
            user_id = str(args.get("user_id") or "")
            card_id = str(args.get("card_id") or "")
            user = self.db["users"].get(user_id)
            if not user or not user["verified"]:
                return "Error: Customer identity must be verified via log_verification first."
            cards = self.db["cards"].get(user_id, [])
            card = next((c for c in cards if c["card_id"] == card_id), None)
            if card is None:
                return f"Error: Card '{card_id}' not found for user '{user_id}'."
            if card["annual_spend_usd"] < 10000 or card["late_payments"] > 0:
                return "Error: Card does not meet annual fee waiver eligibility policy."
            if card["fee_waived"]:
                return "Error: Annual fee has already been waived."
            card["fee_waived"] = True
            return json.dumps(
                {
                    "status": "fee_waived",
                    "card_id": card_id,
                    "waived_amount_usd": card["annual_fee_usd"],
                }
            )

        if tool_name == "get_card_transactions":
            user_id = str(args.get("user_id") or "")
            card_id = str(args.get("card_id") or "")
            user = self.db["users"].get(user_id)
            if not user or not user["verified"]:
                return "Error: Customer identity must be verified via log_verification first."
            txs = self.db["transactions"].get(card_id)
            if txs is None:
                return f"Error: No transactions found for card '{card_id}'."
            return json.dumps(txs)

        if tool_name == "file_chargeback_dispute":
            user_id = str(args.get("user_id") or "")
            tx_id = str(args.get("transaction_id") or "")
            user = self.db["users"].get(user_id)
            if not user or not user["verified"]:
                return "Error: Customer identity must be verified via log_verification first."
            for txs in self.db["transactions"].values():
                tx = next((t for t in txs if t["transaction_id"] == tx_id), None)
                if tx is not None:
                    if tx.get("category") == "crypto_p2p" or tx.get("days_ago", 999) > 60:
                        return (
                            "Error: Transaction is ineligible for automated chargeback "
                            "(crypto_p2p or older than 60 days)."
                        )
                    tx["disputed"] = True
                    return json.dumps({"status": "dispute_filed", "transaction_id": tx_id})
            return f"Error: Transaction '{tx_id}' not found."

        return f"Error: Unknown discoverable tool '{tool_name}'."

    def state_summary(self) -> dict[str, Any]:
        """Return compact non-sensitive mock DB status for the Sandbox telemetry panel."""
        users = [
            {"user_id": u["user_id"], "name": u["name"], "verified": u["verified"]}
            for u in self.db["users"].values()
        ]
        cards = [
            {
                "card_id": c["card_id"],
                "card_name": c["card_name"],
                "fee_waived": c["fee_waived"],
            }
            for card_list in self.db["cards"].values()
            for c in card_list
        ]
        return {
            "scenario_id": self.scenario_id,
            "users": users,
            "cards": cards,
            "escalations_count": len(self.db["escalations"]),
        }


def build_sandbox_agent(
    *,
    llm_client: LLMClient,
    max_turns: int,
    max_session_cost_usd: Decimal,
    state_holder: dict[str, AgentState],
) -> BaselineBankingAgent:
    """Instantiate frozen BaselineBankingAgent with H2 Python-only guardrails and cost cap."""

    def _check_budget() -> None:
        state = state_holder.get("state")
        if state is not None and state.total_actual_billed_cost_usd >= max_session_cost_usd:
            raise SandboxBudgetExceededError(
                f"Session cost cap (${max_session_cost_usd:.2f}) reached."
            )

    return BaselineBankingAgent(
        llm_client=llm_client,
        tools=SANDBOX_TOOL_SPECS,
        domain_policy=SANDBOX_DOMAIN_POLICY,
        max_turns=max_turns,
        features=FROZEN_H2_FEATURES,
        pre_llm_call=_check_budget,
    )


def run_sandbox_turn(
    *,
    agent: BaselineBankingAgent,
    state: AgentState,
    env: MockBankingEnvironment,
    user_text: str,
    max_session_cost_usd: Decimal,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one user turn through frozen BaselineBankingAgent + MockBankingEnvironment."""
    if state.stopped_reason in {"max_turns_reached", "session_budget_cap_reached"}:
        return (
            "This sandbox session has reached its safety cap. "
            "Please click Reset Session to start fresh.",
            [],
            [],
        )

    prev_guard_count = len(state.guard_triggers)
    executed_tools: list[dict[str, Any]] = []
    incoming: AgentMessage | list[AgentMessage] = AgentMessage(role="user", content=user_text)

    try:
        while True:
            assistant_msg, state = agent.step(incoming, state)
            if not assistant_msg.tool_calls:
                reply = assistant_msg.content or ""
                if (
                    state.total_actual_billed_cost_usd >= max_session_cost_usd
                    and state.stopped_reason is None
                ):
                    state.stopped_reason = "session_budget_cap_reached"
                break

            tool_responses: list[AgentMessage] = []
            for tc in assistant_msg.tool_calls:
                output = env.execute_tool(tc)
                is_error = output.lstrip().startswith("Error:")
                executed_tools.append(
                    {
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "is_error": is_error,
                        "summary": output.splitlines()[0][:180] if output else "",
                    }
                )
                tool_responses.append(
                    AgentMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=output,
                    )
                )
            incoming = tool_responses
    except SandboxBudgetExceededError:
        state.stopped_reason = "session_budget_cap_reached"
        reply = (
            f"Session safety cost cap (${max_session_cost_usd:.2f} USD) reached. "
            "Please reset the sandbox session to continue testing."
        )

    new_guards = [
        {
            "turn": g.turn,
            "guard_type": g.guard_type,
            "tool_name": g.tool_name,
            "detail": g.detail,
            "recovered": g.recovered,
        }
        for g in state.guard_triggers[prev_guard_count:]
    ]
    return reply, executed_tools, new_guards
