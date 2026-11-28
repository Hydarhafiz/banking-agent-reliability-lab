# Active Milestone — `milestone-1`

**Title:** Simulator Speed Calibration, Clean Dev Baseline (B0), Oracle Diagnostic & Failure Taxonomy  
**Status:** `done`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M1 Non-Goals & Firewall Rules
- **Unchanged Baseline Agent (`B0`):** `src/agent_core/` (`BaselineBankingAgent` and `LiteLLMClient`) remained untouched and identical to M0.
- **`held_out` Firewall:** Executed ONLY on `smoke` (calibration) and `dev` (`20` tasks). Zero `held_out` tasks were inspected, logged, or executed.
- **Zero `required_documents` Leakage:** `bm25` runs passed `task=None` into `tau2` environment construction; `required_documents` were read strictly offline in `src/eval_harness/diagnostics.py` after runs completed.

## Verified `NL_ASSERTION` Audit Finding
- Across the 97 `banking_knowledge` tasks in `tau2-bench` `v1.0.1`, the single `["DB", "NL_ASSERTION"]` task landed in neither `dev` (`0`) nor `held_out` (`0`) nor `smoke` (`0`) — it remains in the unassigned pool (`1`). No `NL_ASSERTION` LLM judge runs during `dev` or `held_out` evaluations, and upstream `tau2-bench` required zero patching.

---

## Feature Contracts

### `M1-1`: Canonical M1 Specs & Architecture Overview
- **Type:** `planning`
- **Status:** `done`
- **Route:** `["architect-planner"]`
- **Outcome:** Defined `milestone-1` feature contracts in `docs/core/milestone.md`, updated `docs/core/roadmap.md`, recorded the verified `NL_ASSERTION` split audit, and added the System Overview and Mermaid diagram to `docs/core/architecture.md`.
- **Durable Evidence:** `docs/core/{milestone,roadmap,architecture}.md` (`6e55a12`).

### `M1-2`: Evaluation Plumbing, Configs & Offline Diagnostics
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Added `user_llm_args` config support (`drop_params=True` and GPT-5 `temperature` omission when `reasoning_effort` is set), `golden_retrieval` (`role: "diagnostic_oracle"`) validation, atomic per-task persistence and `--resume-dir` / `--task-ids` / `--user-llm-args` / `--run-id` CLI flags in `runner.py`, offline trace/recall/2×2 analyzer `src/eval_harness/diagnostics.py`, M1 configs (`configs/m1_dev_b0_bm25.json`, `configs/m1_dev_oracle_golden.json`), and offline `pytest` coverage (`18/18` pass).
- **Durable Evidence:** `src/eval_harness/{config,manifest,runner,diagnostics}.py`, `configs/m1_dev_*.json`, `tests/test_*.py` (`74b56e3`).

### `M1-3`: Speed Calibration, B0 Dev Baseline, Oracle Diagnostic & Failure Taxonomy
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Calibrated `user_llm` on `task_034` and `task_098` (`gpt-5-nano` `reasoning_effort="low"` cut tokens 82–93% but dropped `request_human_agent_transfer` on `task_034` and role-flipped on `task_098`; switched `user_llm` to `openrouter/openai/gpt-4.1-mini` at `temperature=0.0` and aligned `Orchestrator(..., validate_communication=False)` to upstream `tau2`, cutting user tokens 97.5%–97.8% and latency 47.5%–74.7% with clean tool/stop adherence). Executed 20-task `dev` `B0 (bm25)` (`1/20` pass [`5.0%`], `33.62%` mean doc recall, `13/20` max-turn hits, `$0.448542`) and `Oracle (golden_retrieval)` (`4/20` pass [`20.0%`], `$0.339412`), classified all `19` B0 failures in `docs/m1_baseline_and_diagnostic.md`, and archived sanitized sample manifests. Total M1 USD spend: `$0.859707`.
- **Durable Evidence:** `docs/m1_baseline_and_diagnostic.md`, `artifacts/samples/m1_dev_b0_bm25_manifest.sample.json`, `artifacts/samples/m1_dev_oracle_golden_manifest.sample.json` (`42b7eed`).

### `M1-4`: Milestone 1 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `done`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconciled `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M1 metrics, dropped `(Planned)` markers on implemented M1 components, cleaned up `.sdd/` state, and verified final read-only `ruff` and `pytest` passes.
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap,architecture}.md`, `README.md`.
