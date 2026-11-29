# Active Milestone — `milestone-2`

**Title:** Isolated Dev Ablations, Harness Guardrails & Evidence-Based Selection  
**Status:** `in_progress`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M2 Rules & Control Variables
- **Zero Overfitting / Zero Hardcoded Banking Rules:** Never mention banking document IDs or specific banking policy rules inside system prompts or Python guardrails, and never encode banking-specific `if/else` tool preconditions. Every guardrail in `src/agent_core/` must remain 100% domain-agnostic.
- **Fixed Control Variables (Apples-to-Apples vs. `B0`):** Keep `agent_llm="openrouter/qwen/qwen3.7-flash"`, `user_llm="openrouter/openai/gpt-4.1-mini"` (`temperature=0.0`), `validate_communication=False`, `split="dev"` (20 tasks), `num_trials=1`, `seed=42`, and `max_turns=20` fixed across `B1`, `B2`, `B3`, and `B4`. Each config uses `budget.max_run_cost_usd="2.00"`.
- **Strict `held_out` Firewall:** Never touch, run, or inspect any of the 30 `held_out` tasks.
- **Architecture Boundary:** Keep `src/agent_core/` free of any `tau2` or `eval_harness` imports (`tests/test_architecture_boundary.py` must pass).

---

## Feature Contracts

### `M2-1`: Canonical M2 Specs & Guardrail Architecture
- **Type:** `planning`
- **Status:** `done`
- **Route:** `["architect-planner"]`
- **Scope:** Replace completed `milestone-1` spec in `docs/core/milestone.md` with `milestone-2` feature contracts (`M2-1` through `M2-4`), mark M2 `in_progress` in `docs/core/roadmap.md`, and document cached cost accounting plus modular domain-agnostic guardrails in `docs/core/architecture.md`.
- **Acceptance Criteria:** `M2-1-01` (feature contracts and strict M2 rules defined), `M2-1-02` (`architecture.md` reflects current components and planned M2 guardrails).
- **Durable Evidence:** `docs/core/{milestone,roadmap,architecture}.md`.

### `M2-2`: Cached Cost Accounting, Modular Guardrails & Isolated Ablation Configs
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Scope:**
  1. **Cached Cost Accounting:** Capture OpenRouter `usage.cost` and `cached_tokens` (`prompt_tokens_details.cached_tokens`) across agent and user simulator calls, logging both `actual_billed_cost_usd` (OpenRouter truth with safe list-price fallback) and `uncached_estimated_cost_usd` (list-price upper bound), plus `cache_hit_rate_pct` in traces, manifests, and `diagnostics.py`.
  2. **Modular Feature Flags:** Introduce domain-agnostic `AgentFeatureConfig` in `src/agent_core/` wired from `RunConfig.agent_features` so `B0` stays 100% reproducible when all flags are off.
  3. **Candidate `B1` Module (Tool Protocol & Grounding):** Domain-agnostic prompt grounding (`tool_protocol_grounding`) plus Python recovery guards (`unknown_tool_recovery`, `un_unlocked_tool_guard`, `duplicate_mutating_guard`) with `guard_triggers` (count, type, recovery status) logged in traces/manifests.
  4. **Candidate `B2` Module (Search-Loop Breaker):** Domain-agnostic `duplicate_search_blocker` (normalized query deduplication) and `consecutive_search_cap` (default `4` consecutive search-only turns before structured nudge) with intervention logging.
  5. **Candidate `B3` Support (`bm25_grep`):** Enable `bm25_grep` in `eval_harness/config.py` and update `eval_harness/diagnostics.py` so both `KB_search` and `grep` document hits count toward `required_documents` recall.
  6. **Isolated Configs & Offline Tests:** Add `configs/m2_dev_b1_tool_guard.json`, `configs/m2_dev_b2_search_breaker.json`, `configs/m2_dev_b3_bm25_grep.json` and comprehensive offline `pytest` coverage.
- **Acceptance Criteria:** `M2-2-01` (OpenRouter cost & cache parsing + list-price fallback tested), `M2-2-02` (B1 guards + false-block/recovery logging tested), `M2-2-03` (B2 duplicate search & consecutive cap tested), `M2-2-04` (B3 `bm25_grep` recall extraction tested), `M2-2-05` (`test_architecture_boundary.py`, `ruff`, and full `pytest` pass).
- **Durable Evidence:** `src/agent_core/*`, `src/eval_harness/*`, `configs/m2_dev_b{1,2,3}_*.json`, `tests/test_*.py`.

### `M2-3`: Isolated Dev Ablations (`B1`–`B3`), Evidence-Based Selection & `B4` Run
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Executed `B1` (`0/20` [`0.0%`], `38.89%` recall, `$0.244300`), `B2` (`3/20` [`15.0%`], `41.93%` recall, `9/20` max-turns, `$0.231156`), and `B3` (`2/20` [`10.0%`], `44.37%` recall, `$0.299865`) on `20` `dev` tasks; pruned `B1` (prompt grounding regressed `task_034` without Fail→Pass gains), combined `B2 + B3` into `configs/m2_dev_b4_combined.json` (`1/20` [`5.0%`], `43.05%` recall, `11/20` max-turns, `$0.278918`), and published `docs/m2_ablation_report.md` plus sanitized sample manifests. Total M2 OpenRouter spend: `$1.054239` USD (`$1.666334` uncached estimate).
- **Scope:**
  - Execute `B1`, `B2`, and `B3` independently on all `20` `dev` tasks (`max_turns=20`, `seed=42`, `num_trials=1`).
  - Compare `B0` vs. `B1` vs. `B2` vs. `B3` side-by-side (`pass^1`, doc recall, `max_turns` hits, guardrail triggers & false blocks, latency, tokens, cache hit rate %, actual billed vs. uncached USD cost).
  - Select **only** winning modules into `configs/m2_dev_b4_combined.json`, explicitly pruning non-beneficial/regressing modules, and run `B4` on the `20` `dev` tasks.
  - Publish plain-English `docs/m2_ablation_report.md` with side-by-side comparison, per-task flip analysis, false-block review, pruning rationale, and `max_turns=20` assessment; save sanitized sample manifests under `artifacts/samples/`.
- **Acceptance Criteria:** `M2-3-01` (`B1`–`B3` executed on `20` `dev` tasks), `M2-3-02` (evidence-based `B4` config created and executed on `20` `dev` tasks), `M2-3-03` (`docs/m2_ablation_report.md` and sanitized sample manifests committed).
- **Durable Evidence:** `configs/m2_dev_b4_combined.json`, `docs/m2_ablation_report.md`, `artifacts/samples/m2_dev_*.sample.json`.

### `M2-4`: Milestone 2 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `pending`
- **Route:** `["release-manager-sync"]`
- **Scope:** Reconcile `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M2 metrics and active guardrails (dropping `(Planned)` styling on built M2 components), verify final `ruff` and `pytest` passes, and purge `.sdd/` handoff state.
- **Acceptance Criteria:** `M2-4-01` (canonical docs match verified M2 code and ablation metrics), `M2-4-02` (read-only `ruff` and `pytest` pass, `.sdd/active/milestone-2/` cleaned).
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap,architecture}.md`, `README.md`.
