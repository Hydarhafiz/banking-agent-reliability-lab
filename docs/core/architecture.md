# Architecture — `banking-agent-reliability-lab`

## System Overview

`banking-agent-reliability-lab` evaluates and demonstrates a policy-aware banking customer support agent. The codebase isolates pure agent reasoning and deterministic guardrails (`src/agent_core/`) from both the `tau2-bench` evaluation runner (`src/eval_harness/`) and the portfolio FastAPI web application (`src/web_app/`). Neither `src/agent_core/` nor `src/web_app/` ever imports `tau2` or `eval_harness`, allowing the web service and Docker image to serve curated held-out trace replays (`data/demo_traces/`) at `$0` API cost and run the frozen agent in a passcode-locked synthetic banking sandbox without bundling benchmark dependencies.

## Component Flow

```mermaid
flowchart LR
    CFG["configs/*.json"] --> RUN["eval_harness/runner.py"]
    RUN --> ADP["eval_harness/tau2_adapter.py"]
    ADP --> CORE["agent_core/ (Agent + Guardrails)"]
    ADP --> TAU["tau2-bench v1.0.1"]
    RUN --> ART["artifacts/runs/"]
    ART --> DIAG["eval_harness/diagnostics.py"]
    ART --> EXP["scripts/export_demo_traces.py"]
    EXP --> DEMO["data/demo_traces/"]
    DEMO --> WEB["web_app/ (FastAPI + UI)"]
    CORE --> WEB
```

## Layering & Dependency Rule

- **`src/agent_core/` (Pure Agent Core — Frozen `d5a87ac4`):**
  - `types.py`: Frozen dataclasses (`ToolSpec`, `ToolCall`, `AgentMessage`, `TokenUsage` with `cached_tokens` / `actual_billed_cost_usd` / `uncached_estimated_cost_usd`, `LLMResponse`, `AgentFeatureConfig` including `search_cap_backoff_blocks` and `ungrounded_timestamp_guard`), `LLMClient` Protocol, `GuardTrigger`, and mutable `AgentState`.
  - `guardrails.py`: Domain-agnostic tool-protocol recovery, search-loop breaker, and ungrounded-timestamp guard (`evaluate_tool_calls()`, `apply_incoming_messages()`, `detect_clock_tool()`, `extract_timestamps()`, `normalize_search_query()`, `canonical_call_key()`, `is_mutating_tool()`), configurable via `AgentFeatureConfig` with zero banking-specific rules, active-schema non-search tool hints, and soft search-cap backoff.
  - `baseline_agent.py`: `BaselineBankingAgent` managing conversation history, modular prompt grounding, guardrail interception/recovery loops, token/cache/cost/long-context tracking, and strict `max_turns` enforcement.
  - `litellm_client.py`: `LiteLLMClient` translating `agent_core` messages/tools to LiteLLM OpenRouter calls, rejecting `openrouter/auto`, omitting sampling parameters (`temperature`, `top_p`, `top_k`) when `temperature=None`, forwarding provider-safe extra params (e.g., `reasoning_effort`), enabling OpenRouter Anthropic `cache_control` (`ephemeral`) for Claude models, stripping trailing assistant prefill messages, safely extracting text alongside thinking/reasoning blocks, measuring latency, and capturing OpenRouter `usage.cost` and `cached_tokens` with exact `Decimal` list-price fallback.
  - **Hard Boundary:** Files under `src/agent_core/` must NEVER import `tau2` or `eval_harness`. Enforced by `tests/test_architecture_boundary.py`.

- **`src/eval_harness/` (Benchmark Adapter, Safety Harness & Diagnostics):**
  - `config.py`: `RunConfig`, `BudgetConfig`, `ModelPricing`, `load_run_config()`, `build_agent_llm_args()`, `build_user_llm_args()`, and `bootstrap_runtime_env()`. Validates `retrieval_config`, run `role`, independent `max_turns` vs. `orchestrator_max_steps`, nullable `agent_temperature`, `agent_llm_args`, `user_llm_args`, `agent_features` flags, and `allow_held_out_eval`.
  - `budget.py`: `BudgetGuard` with exact `Decimal` spend accounting across agent and user simulator calls, enforcing `min(max_run_cost_usd, project_cost_ceiling_usd)`.
  - `splits.py`: Deterministic stratified split generator and loader (`configs/task_splits.json`) with `HeldOutFirewallError` blocking any access to `held_out` by default unless explicitly unlocked (`allow_held_out=True`).
  - `openrouter.py`: Queries `https://openrouter.ai/api/v1/models` to verify model availability, tool-calling capability, and per-1M token pricing.
  - `tau2_adapter.py`: `Tau2BaselineAgentAdapter` subclassing `tau2`'s `HalfDuplexAgent`, adapting `tau2` tools and messages to `BaselineBankingAgent`.
  - `manifest.py`: Writes structured JSON run manifests and atomic per-task/per-trial traces to `artifacts/runs/<run_id>/` with `(task_id, trial_idx)` resumption support.
  - `runner.py`: CLI entry point (`python -m eval_harness.runner`) orchestrating validation, model checks, batched OpenRouter embedding cache pre-warming (`data/.embeddings_cache/`), deterministic per-trial seeds, explicit `--confirm-frozen-held-out-eval` firewall unlock, and budget-guarded resumable execution.
  - `diagnostics.py`: Offline trace and manifest analyzer computing `pass^1`..`pass^4`, `at_least_1_of_4`, 95% Wilson CIs, `reward_basis` breakdowns, expected-action completion rates, latency/token/cache/cost metrics, offline `required_documents` recall, guardrail trigger/recovery counts, and paired multi-trial run comparisons (`--compare-run-dir`).

- **`src/web_app/` (FastAPI Portfolio Replay & Passcode-Locked Live Sandbox):**
  - `config.py`: `WebAppSettings` and `load_settings()`, enforcing pinned OpenRouter slugs (`openrouter/auto` rejected), safe `sandbox_enabled` check (`OPENROUTER_API_KEY` + `SANDBOX_ACCESS_CODE`), `max_turns=24`, and `max_session_cost_usd=Decimal("0.25")`.
  - `security.py`: Constant-time `hmac.compare_digest` verification for `X-Sandbox-Passcode`, `X-Forwarded-For`-aware client IP extraction, and thread-safe `SlidingWindowRateLimiter` (`20` sandbox requests/hour/IP).
  - `replay_store.py`: Path-safe read-only loader serving `data/demo_traces/manifest.json` and 5 sanitized paired M3 `held_out` trace bundles at `$0` runtime API cost.
  - `sandbox_env.py`: Three resettable synthetic banking scenarios (*Policy-Eligible Card Fee Waiver*, *Policy-Ineligible Dispute & Escalation*, and *Unauthorized Charge Investigation & Card Replacement*) with a lightweight local mock policy KB and banking tools wired directly into frozen `BaselineBankingAgent` (`H2` Python-only guardrails ON).
  - `sandbox_manager.py`: Thread-safe in-memory session store with TTL eviction (`3600s`), capacity cap, and clean DB/state reset.
  - `main.py` & `static/`: FastAPI routes (`GET /`, `GET /health`, `GET /api/replays*`, `GET /api/sandbox/scenarios`, passcode-gated `POST /api/sandbox/sessions*`) serving a self-contained light/dark technical-editorial HTML/CSS/JS SPA (no Node/React build required).
  - **Hard Boundary:** Files under `src/web_app/` must NEVER import `tau2` or `eval_harness`. Enforced by `tests/test_architecture_boundary.py`.

- **Data, Packaging & Artifacts:**
  - `configs/`: Pinned `task_splits.json` and run configs (`m0`–`m3`).
  - `data/demo_traces/`: Committed sanitized paired M3 trace bundle (`manifest.json` + 5 scenarios) powering Public Trace Replay.
  - `Dockerfile`, `.dockerignore`, `docker-compose.yml`: Slim non-root Python 3.12 container (`UID 1000`, port `7860`) installing only core dependencies (`--no-default-groups`, excluding `tau2-bench`, `artifacts/`, and `vendor/`) for local Docker and Hugging Face Spaces deployment.
  - `vendor/tau2-bench/`: Gitignored shallow clone of `tau2-bench` tag `v1.0.1` providing benchmark data files.
  - `data/.embeddings_cache/`: Gitignored disk cache storing OpenRouter `qwen/qwen3-embedding-8b` document embeddings.
  - `artifacts/`: Gitignored run outputs (`artifacts/runs/`), except small sanitized samples committed under `artifacts/samples/`.
  - `tests/`: Offline `pytest` unit, web, packaging, and architecture-boundary tests (mocked LLM and mocked tools only).
