# Active Milestone — `milestone-2.5`

**Title:** Turn-Budget Calibration & Candidate B5 Refinement (`dev` Split)  
**Status:** `in_progress`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M2.5 Rules & Control Variables
- **Zero Overfitting / Zero Hardcoded Banking Rules:** Never mention banking document IDs, banking policy text, or banking-specific Python preconditions anywhere. All guardrails in `src/agent_core/` must remain 100% domain-agnostic.
- **Fixed Control Variables:** Keep `agent_llm="openrouter/qwen/qwen3.7-flash"`, `user_llm="openrouter/openai/gpt-4.1-mini"` (`temperature=0.0`), `validate_communication=False`, `retrieval_config="bm25"`, `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, and `orchestrator_max_steps=200` fixed across `B0_40` and `B5`. Each config uses `budget.max_run_cost_usd="2.00"`.
- **Strict `held_out` Firewall:** Run ONLY on the `20` `dev` tasks. Never touch, run, or inspect any of the `30` `held_out` tasks.
- **Architecture Boundary:** Keep `src/agent_core/` free of any `tau2` or `eval_harness` imports (`tests/test_architecture_boundary.py` must stay green).

---

## Feature Contracts

### `M2.5-1`: Canonical M2.5 Specs & Architecture Update
- **Type:** `planning`
- **Status:** `done`
- **Route:** `["architect-planner"]`
- **Scope:** Replace completed `milestone-2` spec in `docs/core/milestone.md` with `milestone-2.5` feature contracts (`M2.5-1` through `M2.5-4`), add `M2.5` (`in_progress`) to `docs/core/roadmap.md`, and update `docs/core/architecture.md` with independent `orchestrator_max_steps` (`200`) and refined search-cap recovery/backoff semantics.
- **Acceptance Criteria:** `M2.5-1-01` (feature contracts and strict M2.5 rules defined), `M2.5-1-02` (`architecture.md` and `roadmap.md` aligned with M2.5 plan).
- **Durable Evidence:** `docs/core/{milestone,roadmap,architecture}.md`.

### `M2.5-2`: Independent `orchestrator_max_steps`, Search-Cap Backoff & `B0_40` / `B5` Configs
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Wired `orchestrator_max_steps` (`200` default, `--orchestrator-max-steps` CLI override) independently from `max_turns` across `config.py`, `manifest.py`, and `runner.py`; refined `consecutive_search_cap` with active-schema non-search tool hints and `search_cap_backoff_blocks=2` soft backoff while keeping `duplicate_search_blocker` unconditional and `B1` Python-only guards independent from `tool_protocol_grounding`; added `configs/m25_dev_b0_40turns.json` and `configs/m25_dev_b5_refined.json`; `ruff format/check` and `29/29` offline `pytest` pass.
- **Scope:**
  1. **Separate `max_turns` vs. `tau2` Orchestrator `max_steps`:** Expose and wire `orchestrator_max_steps` (default `200`, matching upstream `tau2-bench v1.0.1` `DEFAULT_MAX_STEPS`) across `eval_harness/config.py`, `eval_harness/manifest.py`, and `eval_harness/runner.py` independently from `agent_core`'s `max_turns` (`40`).
  2. **Refine Search-Loop Breaker (Domain-Agnostic):** Keep `duplicate_search_blocker` unconditional; update `consecutive_search_cap` in `src/agent_core/` to list currently available non-search tools from active `ToolSpec` schema and apply a configurable soft backoff (`search_cap_backoff_blocks`, default `2`) allowing `1` fresh non-duplicate search after consecutive cap blocks before re-arming the cap; keep `B1` Python-only tool guards (`unknown_tool_recovery`, `un_unlocked_tool_guard`, `duplicate_mutating_guard`) cleanly toggleable independently from `tool_protocol_grounding`.
  3. **M2.5 Configs & Offline Tests:** Add `configs/m25_dev_b0_40turns.json` (`B0_40`) and `configs/m25_dev_b5_refined.json` (`B5`), and update offline `pytest` coverage for independent `orchestrator_max_steps` wiring, refined `consecutive_search_cap` backoff + tool hint + unconditional duplicate blocking, and `B0_40`/`B5` config validation.
- **Acceptance Criteria:** `M2.5-2-01` (independent `orchestrator_max_steps=200` vs. `max_turns` verified), `M2.5-2-02` (search-cap backoff, fresh-query allowance, duplicate unconditional block, and dynamic non-search tool hint verified), `M2.5-2-03` (`B0_40` and `B5` configs validated and `ruff`/`pytest` green).
- **Durable Evidence:** `src/agent_core/*`, `src/eval_harness/*`, `configs/m25_dev_*.json`, `tests/test_*.py`.

### `M2.5-3`: `B0_40` & `B5` Dev Runs, Diagnostics & Refinement Report
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Executed `B0_40` (`1/20` [`5.0%`], `39.33%` macro recall, `1/20` max-turns, `4/2` direct/un-unlocked tool errors, `15,043,349` tokens, `$0.520926` billed) and `B5` (`1/20` [`5.0%`], `40.95%` macro recall, `1/20` max-turns, `0/0` tool errors, `36` triggers / `32` recovered / `0` false blocks, `13,252,768` tokens, `$0.431932` billed) on `20` `dev` tasks (`max_turns=40`, `orchestrator_max_steps=200`, `seed=42`, `num_trials=1`); verified `task_034` stayed Passing and `task_073` avoided cap-retry burn (`3` triggers vs. `10` in `B4`); published `docs/m25_refinement_report.md` recommending `B5` freeze over `B0_40` for M3 and saved sanitized sample manifests under `artifacts/samples/`. Total M2.5 OpenRouter spend: `$0.952858` USD (`$1.315103` uncached estimate).
- **Scope:**
  - Verify OpenRouter models (`--check-models-only`), then execute `B0_40` (`configs/m25_dev_b0_40turns.json`) and `B5` (`configs/m25_dev_b5_refined.json`) on all `20` `dev` tasks (`bm25`, `max_turns=40`, `orchestrator_max_steps=200`, `num_trials=1`, `seed=42`, `max_run_cost_usd=$2.00`).
  - Run offline diagnostics (`eval_harness.diagnostics`) on both runs.
  - Publish `docs/m25_refinement_report.md` comparing `B0 (20t)` vs. `B0_40 (40t)` vs. `B5 (40t)` across `pass^1`, doc recall, `max_turns` hits, direct/un-unlocked tool errors, guard triggers/recoveries/false blocks, p50/p95 latency, total tokens, cache hit rate %, actual OpenRouter billed USD cost, per-task flip table (including `task_034` and `task_073`), and M3 freeze recommendation (`B0_40` vs. `B5` on `held_out` × 4 trials); save sanitized sample manifests under `artifacts/samples/`.
- **Acceptance Criteria:** `M2.5-3-01` (`B0_40` and `B5` completed on `20` `dev` tasks within budget), `M2.5-3-02` (`docs/m25_refinement_report.md` and sanitized sample manifests committed).
- **Durable Evidence:** `docs/m25_refinement_report.md`, `artifacts/samples/m25_dev_*.sample.json`.

### `M2.5-4`: Milestone 2.5 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `pending`
- **Route:** `["release-manager-sync"]`
- **Scope:** Reconcile `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M2.5 results, purge `.sdd/` state, and confirm `ruff` and `pytest` pass.
- **Acceptance Criteria:** `M2.5-4-01` (canonical docs match verified M2.5 metrics and code), `M2.5-4-02` (clean worktree and passing offline checks).
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap,architecture}.md`, `README.md`.
