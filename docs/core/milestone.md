# Active Milestone — `milestone-0`

**Title:** Benchmark Feasibility, Project Skeleton & Smoke Test  
**Status:** `in_progress`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Non-Goals (Strictly Deferred)
- No LangGraph, MCP, multi-agent orchestration, Qdrant, embeddings, shell/sandbox search, Docker, or FastAPI.
- No custom safety guardrails or prompt tuning (minimal clean baseline only).
- Never inspect, log, or execute any task from the `held_out` split.

---

## Feature Contracts

### `M0-1`: Canonical SDD Specs & Repository Policy
- **Type:** `planning`
- **Status:** `done`
- **Route:** `["architect-planner"]`
- **Outcome:** Establish `.gitignore`, `.env.example`, `README.md`, and canonical SDD docs (`roadmap.md`, `milestone.md`, `architecture.md`, `planning-sources.md`).
- **Scope / Non-Goals:** Repo structure, secrets policy, and milestone plan only; no product code or dependency installation.
- **Entry Gate:** Empty Git repository on `main`.
- **Exit Gate & Acceptance (`M0-1-01`, `M0-1-02`):** `.sdd/` ignored, `.env.example` placeholder-only, `sdd_preflight.py` passes, and one planning commit created.
- **Durable Evidence:** `docs/core/{roadmap,milestone,architecture,planning-sources}.md`, `README.md`, `.gitignore`, `.env.example`.

### `M0-2`: Pinned Environment, Benchmark Audit & Deterministic Task Splits
- **Type:** `build`
- **Status:** `pending`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Python 3.12 + `uv` environment pinned to `tau2-bench` `v1.0.1` (`knowledge` extra), `banking_knowledge` audit in `docs/m0_benchmark_audit.md`, deterministic `configs/task_splits.json` (`dev=20`, `held_out=30`, `smoke=5` from `dev`), and `configs/m0_smoke.json`.
- **Scope / Non-Goals:** Pinned environment, data setup helper, audit doc, split builder/firewall, and offline split tests; no agent implementation or live LLM calls.
- **Entry Gate:** `M0-1` committed.
- **Exit Gate & Acceptance (`M0-2-01`..`M0-2-04`):** `tau2 check-data` passes with `v1.0.1` data, `docs/m0_benchmark_audit.md` documents task/doc counts, grading mechanics, and issues #574/#599 status without patching `tau2-bench`, `tests/test_task_splits.py` and `ruff` pass.
- **Durable Evidence:** `.python-version`, `pyproject.toml`, `uv.lock`, `scripts/setup_tau2_data.sh`, `src/eval_harness/splits.py`, `configs/task_splits.json`, `configs/m0_smoke.json`, `docs/m0_benchmark_audit.md`, `tests/test_task_splits.py`.

### `M0-3`: Baseline Agent Core, `tau2` Adapter, Budget Guard & Manifest Writer
- **Type:** `build`
- **Status:** `pending`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Pure `src/agent_core/` (`BaselineBankingAgent`, `LiteLLMClient`, typed contracts) decoupled from `tau2`/`eval_harness`, plus `src/eval_harness/` (`config.py`, `budget.py`, `openrouter.py`, `tau2_adapter.py`, `manifest.py`, `runner.py`) and full offline `pytest` suite.
- **Scope / Non-Goals:** Minimal baseline only (`bm25` retrieval, bounded turns, `$2.00` run / `$20.00` project budget guard, no `openrouter/auto`); no custom guardrails or prompt tuning.
- **Entry Gate:** `M0-2` committed.
- **Exit Gate & Acceptance (`M0-3-01`..`M0-3-05`):** AST boundary check passes, offline mocked agent/adapter/budget/config/manifest tests pass, `ruff format --check` and `ruff check` pass.
- **Durable Evidence:** `src/agent_core/*.py`, `src/eval_harness/*.py`, `tests/test_*.py`.

### `M0-4`: Live 5-Task OpenRouter Smoke Test & Report
- **Type:** `verification-only`
- **Status:** `pending`
- **Route:** `["tdd-loop"]`
- **Outcome:** Verify OpenRouter model slugs, execute 1-trial smoke run across the 5 `smoke` tasks using `bm25`, archive a sanitized sample manifest, and publish `docs/m0_smoke_report.md`.
- **Scope / Non-Goals:** Verification on `smoke` split only; never run `held_out`.
- **Entry Gate:** `M0-3` committed and `OPENROUTER_API_KEY` available in runtime environment / `.env`.
- **Exit Gate & Acceptance (`M0-4-01`..`M0-4-03`):** Model check passes, 5-task smoke manifest & traces recorded under `artifacts/runs/`, `artifacts/samples/m0_smoke_manifest.sample.json` and `docs/m0_smoke_report.md` committed, offline `pytest` + `ruff` pass.
- **Durable Evidence:** `docs/m0_smoke_report.md`, `artifacts/samples/m0_smoke_manifest.sample.json`.

### `M0-5`: Milestone 0 Closure & Reconciliation
- **Type:** `documentation-release`
- **Status:** `pending`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconcile canonical documentation against verified repository state, update `roadmap.md` with M0 summary, ensure clean worktree and `.sdd/` cleanup, and report M0 Exit Gate metrics.
- **Entry Gate:** `M0-4` committed.
- **Exit Gate & Acceptance (`M0-5-01`):** All canonical docs accurate, final read-only `ruff` + `pytest` pass, `.sdd/` purged locally, single reconciliation commit created.
- **Durable Evidence:** Updated `docs/core/{roadmap,milestone,architecture}.md`, `README.md`.
