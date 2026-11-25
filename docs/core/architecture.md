# Architecture — `banking-agent-reliability-lab`

## Layering & Dependency Rule

```text
configs/*.json ──▶ src/eval_harness/ ──▶ src/agent_core/
                        │
                        ▼
               tau2-bench (v1.0.1)
```

- **`src/agent_core/` (Pure Agent Core):**
  - `types.py`: Frozen dataclasses (`ToolSpec`, `ToolCall`, `AgentMessage`, `TokenUsage`, `LLMResponse`), `LLMClient` Protocol, and mutable `AgentState`.
  - `baseline_agent.py`: `BaselineBankingAgent` managing conversation history, tool call dispatch, token/cost tracking, and strict `max_turns` enforcement.
  - `litellm_client.py`: `LiteLLMClient` translating `agent_core` messages/tools to LiteLLM OpenRouter calls, rejecting `openrouter/auto`, measuring latency, and computing `Decimal` USD cost.
  - **Hard Boundary:** Files under `src/agent_core/` must NEVER import `tau2` or `eval_harness`. Enforced by `tests/test_architecture_boundary.py`.

- **`src/eval_harness/` (Benchmark Adapter & Safety Harness):**
  - `config.py`: `RunConfig`, `BudgetConfig`, `ModelPricing`, `load_run_config()`, and `bootstrap_runtime_env()` (loads `.env` without leaking secrets and configures `TAU2_DATA_DIR` before importing `tau2`).
  - `budget.py`: `BudgetGuard` with exact `Decimal` spend accounting across agent and user simulator calls, enforcing `min(max_run_cost_usd, project_cost_ceiling_usd)`.
  - `splits.py`: Deterministic stratified split generator and loader (`configs/task_splits.json`) with `HeldOutFirewallError` blocking any access to `held_out`.
  - `openrouter.py`: Queries `https://openrouter.ai/api/v1/models` to verify model availability, tool-calling capability, and per-1M token pricing.
  - `tau2_adapter.py`: `Tau2BaselineAgentAdapter` subclassing `tau2`'s `HalfDuplexAgent`, adapting `tau2` tools (including `bm25` knowledge tools) and messages (`UserMessage`, `ToolMessage`, `MultiToolMessage`) to `BaselineBankingAgent`.
  - `manifest.py`: Writes structured JSON run manifests and per-task traces to `artifacts/runs/<run_id>/`.
  - `runner.py`: CLI entry point (`python -m eval_harness.runner`) orchestrating validation, model checks, budget-guarded `tau2` execution, and artifact writing.

- **Data & Artifacts:**
  - `configs/`: Pinned `task_splits.json` and run configs (e.g., `m0_smoke.json`).
  - `vendor/tau2-bench/`: Gitignored shallow clone of `tau2-bench` tag `v1.0.1` providing benchmark data files.
  - `artifacts/`: Gitignored run outputs (`artifacts/runs/`), except small sanitized samples committed under `artifacts/samples/`.
  - `tests/`: Offline `pytest` unit and contract tests (mocked LLM and mocked tools only).
