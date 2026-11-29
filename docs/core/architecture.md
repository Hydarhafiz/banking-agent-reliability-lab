# Architecture — `banking-agent-reliability-lab`

## System Overview

`banking-agent-reliability-lab` evaluates a policy-aware banking customer support agent against simulated banking customers on Sierra Research's `tau2-bench` (`banking_knowledge` domain, pinned to `v1.0.1`). The codebase separates pure agent logic (`src/agent_core/`) from benchmark orchestration, spend limits, and trace analysis (`src/eval_harness/`), so agent improvements can be tested in isolation without coupling to benchmark internals. Runs are configured via JSON files in `configs/`, bounded by exact `Decimal` USD budget limits and a `held_out` split firewall, and persisted atomically per task to `artifacts/runs/` for offline failure analysis.

## Component Flow

```mermaid
flowchart LR
    CFG["configs/*.json"] --> RUN["eval_harness/runner.py"]
    RUN --> ADP["eval_harness/tau2_adapter.py"]
    ADP --> CORE["agent_core/ (BaselineBankingAgent)"]
    ADP --> TAU["tau2-bench v1.0.1 (bm25 / golden_retrieval)"]
    RUN --> ART["artifacts/runs/ (manifest + traces)"]
    ART --> DIAG["eval_harness/diagnostics.py"]
    CORE -.-> GRD["agent_core/guardrails.py (Planned)"]

    classDef planned stroke-dasharray: 5 5;
    class GRD planned;
```

## Layering & Dependency Rule

- **`src/agent_core/` (Pure Agent Core):**
  - `types.py`: Frozen dataclasses (`ToolSpec`, `ToolCall`, `AgentMessage`, `TokenUsage`, `LLMResponse`), `LLMClient` Protocol, and mutable `AgentState`.
  - `baseline_agent.py`: `BaselineBankingAgent` managing conversation history, tool call dispatch, token/cost tracking, and strict `max_turns` enforcement.
  - `litellm_client.py`: `LiteLLMClient` translating `agent_core` messages/tools to LiteLLM OpenRouter calls, rejecting `openrouter/auto`, measuring latency, and computing `Decimal` USD cost.
  - **Hard Boundary:** Files under `src/agent_core/` must NEVER import `tau2` or `eval_harness`. Enforced by `tests/test_architecture_boundary.py`.

- **`src/eval_harness/` (Benchmark Adapter, Safety Harness & Diagnostics):**
  - `config.py`: `RunConfig`, `BudgetConfig`, `ModelPricing`, `load_run_config()`, `build_user_llm_args()`, and `bootstrap_runtime_env()`. Validates `retrieval_config` (`bm25` or `golden_retrieval`), run `role` (`candidate_eval`, `diagnostic_oracle`, `calibration`), and optional `user_llm_args` (passing `drop_params=True` and omitting auto-injected `temperature` when `reasoning_effort` is configured).
  - `budget.py`: `BudgetGuard` with exact `Decimal` spend accounting across agent and user simulator calls, enforcing `min(max_run_cost_usd, project_cost_ceiling_usd)`.
  - `splits.py`: Deterministic stratified split generator and loader (`configs/task_splits.json`) with `HeldOutFirewallError` blocking any access to `held_out`.
  - `openrouter.py`: Queries `https://openrouter.ai/api/v1/models` to verify model availability, tool-calling capability, and per-1M token pricing.
  - `tau2_adapter.py`: `Tau2BaselineAgentAdapter` subclassing `tau2`'s `HalfDuplexAgent`, adapting `tau2` tools (including `bm25` knowledge tools) and messages (`UserMessage`, `ToolMessage`, `MultiToolMessage`) to `BaselineBankingAgent`.
  - `manifest.py`: Writes structured JSON run manifests and per-task traces atomically (`write_manifest()`, `write_task_trace()`) to `artifacts/runs/<run_id>/`, with `load_completed_task_traces()` for error-free task resumption.
  - `runner.py`: CLI entry point (`python -m eval_harness.runner`) orchestrating validation, model checks, budget-guarded resumable `tau2` execution (`--task-ids`, `--resume-dir`, `--user-llm-args`, `--run-id`), `validate_communication=False` matching upstream `tau2`, and strict isolation (`task=None` passed to `tau2` under `bm25`; `task=task` only under `role="diagnostic_oracle"` `golden_retrieval`).
  - `diagnostics.py`: Offline trace and manifest analyzer computing `pass^1`, p50/p95 latency and tool calls, agent/user token and `Decimal` USD breakdowns, offline `required_documents` recall from `KB_search` outputs, automated trace failure signals, and 2×2 `bm25` vs. `golden_retrieval` comparison matrices (enforcing `HeldOutFirewallError`).

- **Data & Artifacts:**
  - `configs/`: Pinned `task_splits.json` and run configs (`m0_smoke.json`, `m1_dev_b0_bm25.json`, `m1_dev_oracle_golden.json`).
  - `vendor/tau2-bench/`: Gitignored shallow clone of `tau2-bench` tag `v1.0.1` providing benchmark data files.
  - `artifacts/`: Gitignored run outputs (`artifacts/runs/`), except small sanitized samples committed under `artifacts/samples/`.
  - `tests/`: Offline `pytest` unit and contract tests (mocked LLM and mocked tools only).
