# Active Milestone — `milestone-1`

**Title:** Simulator Speed Calibration, Clean Dev Baseline (B0), Oracle Diagnostic & Failure Taxonomy  
**Status:** `in_progress`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M1 Non-Goals & Firewall Rules
- **Unchanged Baseline Agent (`B0`):** Do NOT modify `src/agent_core/` (`BaselineBankingAgent` or `LiteLLMClient`). No search-loop blockers, no tool-unlock fixes, and no system prompt edits in M1.
- **`held_out` Firewall:** Run ONLY on `smoke` (2-task calibration) and `dev` (20 tasks). Never inspect, log, or execute any task from `held_out`.
- **Zero `required_documents` Leakage:** In `bm25` runs, pass `task=None` into `tau2` environment construction; `required_documents` may ONLY be read offline *after* simulations complete to compute diagnostic document recall.

## Verified `NL_ASSERTION` Audit Finding
- Across the 97 `banking_knowledge` tasks in `tau2-bench` `v1.0.1`, the single `["DB", "NL_ASSERTION"]` task landed in neither `dev` (`0`) nor `held_out` (`0`) nor `smoke` (`0`) — it remains in the unassigned pool (`1`). No `NL_ASSERTION` LLM judge runs during `dev` or `held_out` evaluations, and upstream `tau2-bench` requires zero patching.

---

## Feature Contracts

### `M1-1`: Canonical M1 Specs & Architecture Overview
- **Type:** `planning`
- **Status:** `done`
- **Route:** `["architect-planner"]`
- **Outcome:** Define `milestone-1` feature contracts in `docs/core/milestone.md`, update `docs/core/roadmap.md`, record the verified `NL_ASSERTION` split audit, and update `docs/core/architecture.md` with a plain-English System Overview and Mermaid component diagram.
- **Scope / Non-Goals:** Planning and canonical documentation only; no code or config edits.
- **Entry Gate:** M0 reconciled on `main` (`7859682`).
- **Exit Gate & Acceptance (`M1-1-01`, `M1-1-02`):** `sdd_preflight.py` passes, `docs/core/{milestone,roadmap,architecture}.md` aligned with M1 rules and `NL_ASSERTION` audit, one planning commit created.
- **Durable Evidence:** `docs/core/{milestone,roadmap,architecture}.md`.

### `M1-2`: Evaluation Plumbing, Configs & Offline Diagnostics
- **Type:** `build`
- **Status:** `pending`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Add `user_llm_args` config support (with `drop_params=True` and GPT-5 safe parameter handling), `golden_retrieval` (`role: "diagnostic_oracle"`) validation, per-task atomic persistence and `--resume-dir` / `--task-ids` / `--user-llm-args` / `--run-id` CLI flags in `runner.py`, offline trace analyzer `src/eval_harness/diagnostics.py`, M1 configs (`configs/m1_dev_b0_bm25.json`, `configs/m1_dev_oracle_golden.json`), and offline `pytest` coverage.
- **Scope / Non-Goals:** `src/eval_harness/`, `configs/`, and `tests/` only; zero edits to `src/agent_core/`.
- **Entry Gate:** `M1-1` committed.
- **Exit Gate & Acceptance (`M1-2-01`..`M1-2-04`):** `test_architecture_boundary.py` passes, offline `pytest` suite covers `user_llm_args`, `golden_retrieval` diagnostic role tagging, resumable runner, and `diagnostics.py` signals/recall/2×2 matrix; `ruff format --check` and `ruff check` pass.
- **Durable Evidence:** `src/eval_harness/{config,manifest,runner,diagnostics}.py`, `configs/m1_dev_*.json`, `tests/test_*.py`.

### `M1-3`: Speed Calibration, B0 Dev Baseline, Oracle Diagnostic & Failure Taxonomy
- **Type:** `verification-only`
- **Status:** `pending`
- **Route:** `["tdd-loop"]`
- **Outcome:** Run 2-task speed calibration (`task_034`, `task_098`) with `reasoning_effort="low"`, execute 20-task `dev` `B0 (bm25)` and 20-task `dev` `Oracle (golden_retrieval)` runs, inspect every failed `bm25` trace, and publish `docs/m1_baseline_and_diagnostic.md` with calibration results, headline table, 2×2 comparison matrix, per-task failure taxonomy, and ranked M2 recommendations.
- **Scope / Non-Goals:** Calibration on `smoke` subset and evaluation on `dev` only; never touch `held_out` or `src/agent_core/`.
- **Entry Gate:** `M1-2` committed and `OPENROUTER_API_KEY` available in runtime environment.
- **Exit Gate & Acceptance (`M1-3-01`..`M1-3-04`):** Calibration verified before 20-task runs; all 20 `dev` tasks accounted for in both `B0 (bm25)` and `Oracle (golden_retrieval)`; `docs/m1_baseline_and_diagnostic.md` and sanitized sample manifests committed; `ruff` and `pytest` pass.
- **Durable Evidence:** `docs/m1_baseline_and_diagnostic.md`, `artifacts/samples/m1_dev_*.sample.json`.

### `M1-4`: Milestone 1 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `pending`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconcile `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M1 metrics, drop `(Planned)` labels for implemented M1 components, clean up `.sdd/` state, and verify final read-only `ruff` and `pytest` results.
- **Entry Gate:** `M1-3` committed.
- **Exit Gate & Acceptance (`M1-4-01`):** All canonical docs and `README.md` reflect verified M1 state, `.sdd/active/milestone-1/` purged locally, single reconciliation commit created.
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap,architecture}.md`, `README.md`.
