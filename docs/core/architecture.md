# Architecture — `banking-agent-reliability-lab`

## System Overview

`banking-agent-reliability-lab` evaluates a policy-aware banking customer support agent against simulated banking customers on Sierra Research's `tau2-bench` (`banking_knowledge` domain, pinned to `v1.0.1`). The codebase separates pure agent logic (`src/agent_core/`) from benchmark orchestration, spend limits, and trace analysis (`src/eval_harness/`), so agent improvements and domain-agnostic guardrails can be tested in isolation without coupling to benchmark internals. Runs are configured via JSON files in `configs/`, bounded by exact `Decimal` USD budget limits and a `held_out` split firewall, and persisted atomically per task to `artifacts/runs/` for offline failure analysis.

## Component Flow

```mermaid
flowchart LR
    CFG["configs/*.json"] --> RUN["eval_harness/runner.py"]
    RUN --> ADP["eval_harness/tau2_adapter.py"]
    ADP --> CORE["agent_core/ (Agent + Guardrails)"]
    CORE --> GRD["agent_core/guardrails.py"]
    ADP --> TAU["tau2-bench v1.0.1 (bm25 / qwen_embeddings / golden)"]
    RUN --> ART["artifacts/runs/ (manifest + traces)"]
    ART --> DIAG["eval_harness/diagnostics.py"]
```

## Layering & Dependency Rule

- **`src/agent_core/` (Pure Agent Core):**
  - `types.py`: Frozen dataclasses (`ToolSpec`, `ToolCall`, `AgentMessage`, `TokenUsage` with `cached_tokens` / `actual_billed_cost_usd` / `uncached_estimated_cost_usd`, `LLMResponse`, `AgentFeatureConfig` including `search_cap_backoff_blocks` and `ungrounded_timestamp_guard`), `LLMClient` Protocol, `GuardTrigger`, and mutable `AgentState`.
  - `guardrails.py`: Domain-agnostic tool-protocol recovery, search-loop breaker, and ungrounded-timestamp guard (`evaluate_tool_calls()`, `apply_incoming_messages()`, `detect_clock_tool()`, `extract_timestamps()`, `normalize_search_query()`, `canonical_call_key()`, `is_mutating_tool()`), configurable via `AgentFeatureConfig` with zero banking-specific rules, active-schema non-search tool hints, and soft search-cap backoff.
  - `baseline_agent.py`: `BaselineBankingAgent` managing conversation history, modular prompt grounding, guardrail interception/recovery loops, token/cache/cost/long-context tracking, and strict `max_turns` enforcement.
  - `litellm_client.py`: `LiteLLMClient` translating `agent_core` messages/tools to LiteLLM OpenRouter calls, rejecting `openrouter/auto`, omitting sampling parameters (`temperature`, `top_p`, `top_k`) when `temperature=None`, forwarding provider-safe extra params (e.g., `reasoning_effort`), enabling OpenRouter Anthropic `cache_control` (`ephemeral`) for Claude models, stripping trailing assistant prefill messages, safely extracting text alongside thinking/reasoning blocks, measuring latency, and capturing OpenRouter `usage.cost` and `cached_tokens` with exact `Decimal` list-price fallback.
  - **Hard Boundary:** Files under `src/agent_core/` must NEVER import `tau2` or `eval_harness`. Enforced by `tests/test_architecture_boundary.py`.

- **`src/eval_harness/` (Benchmark Adapter, Safety Harness & Diagnostics):**
  - `config.py`: `RunConfig`, `BudgetConfig`, `ModelPricing`, `load_run_config()`, `build_agent_llm_args()`, `build_user_llm_args()`, and `bootstrap_runtime_env()`. Validates `retrieval_config` (`bm25`, `bm25_grep`, `qwen_embeddings`, `qwen_embeddings_grep`, or `golden_retrieval`, rejecting `*_reranker` and `openai_embeddings*`), run `role` (`candidate_eval`, `diagnostic_oracle`, `calibration`), independent `max_turns` vs. `orchestrator_max_steps` (default `200`), nullable `agent_temperature`, `agent_llm_args`, `user_llm_args`, optional `agent_features` flags, and `allow_held_out_eval` (requiring explicit `confirm_frozen_held_out_eval=True` alongside `allow_held_out_eval=True` to unlock `held_out`).
  - `budget.py`: `BudgetGuard` with exact `Decimal` spend accounting across agent and user simulator calls, enforcing `min(max_run_cost_usd, project_cost_ceiling_usd)`.
  - `splits.py`: Deterministic stratified split generator and loader (`configs/task_splits.json`) with `HeldOutFirewallError` blocking any access to `held_out` by default unless explicitly unlocked (`allow_held_out=True`).
  - `openrouter.py`: Queries `https://openrouter.ai/api/v1/models` to verify model availability, tool-calling capability, and per-1M token pricing.
  - `tau2_adapter.py`: `Tau2BaselineAgentAdapter` subclassing `tau2`'s `HalfDuplexAgent`, adapting `tau2` tools (preserving `mutates_state` metadata without leaking `tau2` types) and messages to `BaselineBankingAgent`.
  - `manifest.py`: Writes structured JSON run manifests and atomic per-task/per-trial traces (`traces/{task_id}.json` for single-trial or `traces/{task_id}__trial_{trial_idx}.json` for multi-trial runs) to `artifacts/runs/<run_id>/`, including `agent_core_git_sha`, `actual_billed_cost_usd`, `uncached_estimated_cost_usd`, `cache_hit_rate_pct`, `guard_triggers`, and `warnings` (including 100k+ prompt-token long-context tier alerts), with `load_completed_trial_traces()` for error-free `(task_id, trial_idx)` resumption.
  - `runner.py`: CLI entry point (`python -m eval_harness.runner`) orchestrating validation, model checks, batched OpenRouter embedding cache pre-warming (`ensure_qwen_embeddings_cache()` for `qwen_embeddings*` under `data/.embeddings_cache/`), deterministic per-trial seeds (`seed + trial_idx`), explicit `--confirm-frozen-held-out-eval` firewall unlock with clean `src/agent_core/` check, budget-guarded resumable `tau2` execution (`--task-ids`, `--resume-dir`, `--user-llm-args`, `--run-id`, `--orchestrator-max-steps`), independent `max_steps=orchestrator_max_steps` (`200` default), `validate_communication=False` matching upstream `tau2`, OpenRouter user-simulator `raw_data` usage/cost extraction, and strict `task=None` isolation under all non-oracle retrieval configs.
  - `diagnostics.py`: Offline trace and manifest analyzer computing `pass^1`..`pass^4`, `at_least_1_of_4`, 95% Wilson CIs, `reward_basis` (`DB` vs. `ACTION`) breakdowns, internal expected-action completion rates, p50/p95/mean latency and tool calls, agent/user token, cache hit rate %, actual vs. uncached `Decimal` USD breakdowns, mean cost per attempted simulation, cost per successful simulation, offline `required_documents` recall across `KB_search` and `grep` outputs, guardrail trigger/recovery/unrecovered counts, 2×2 `bm25` vs. `golden_retrieval` comparison matrices, and paired multi-trial run comparisons (`--compare-run-dir`, enforcing `HeldOutFirewallError` unless `--confirm-frozen-held-out-eval` is passed).

- **Data & Artifacts:**
  - `configs/`: Pinned `task_splits.json` and run configs (`m0_smoke.json`, `m1_dev_*.json`, `m2_dev_*.json`, `m25_dev_*.json`, `m26_*.json`, `m27_*.json`, `m28_*.json`, `m3_held_out_*.json`).
  - `vendor/tau2-bench/`: Gitignored shallow clone of `tau2-bench` tag `v1.0.1` providing benchmark data files.
  - `data/.embeddings_cache/`: Gitignored disk cache storing OpenRouter `qwen/qwen3-embedding-8b` document embeddings computed by `tau2`.
  - `artifacts/`: Gitignored run outputs (`artifacts/runs/`), except small sanitized samples committed under `artifacts/samples/`.
  - `tests/`: Offline `pytest` unit and contract tests (mocked LLM and mocked tools only).
