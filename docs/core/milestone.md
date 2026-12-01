# Active Milestone — `milestone-2.7`

**Title:** Single-Variable Reasoning Effort Check (`H1 low` vs. `H1 medium` on `dev`)  
**Status:** `done`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M2.7 Single-Variable Rules
1. **Zero Code Changes to `src/agent_core/`:** Do not tweak prompts, `ungrounded_timestamp_guard`, or add new guardrails. Keep every line of agent and guardrail logic identical to `m26_dev_h1_haiku_b5plus`.
2. **Change ONLY `reasoning_effort` (`"low"` → `"medium"`):**
   - `configs/m27_dev_h1_haiku_medium.json` is copied identically from `configs/m26_dev_h1_haiku_b5plus.json`, changing ONLY `agent_llm_args.reasoning_effort` (`"medium"`) and `budget.max_run_cost_usd` (`"2.00"` safety cap).
   - Keep `agent_llm="openrouter/anthropic/claude-haiku-5.5"`, `agent_temperature=null`, OpenRouter Anthropic `cache_control` ON, `user_llm="openrouter/openai/gpt-4.1-mini"` (`temperature=0.0`, `validate_communication=False`), `retrieval_config="bm25"`, `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, and `orchestrator_max_steps=200`.
3. **Run ONLY `H1 (medium)`:** Do not run `H0 (medium)` and never touch `held_out`. Decide after reviewing `H1 (medium)` whether to freeze `low` or `medium` for M3 (`held_out` × 4 trials).

---

## Feature Contracts

### `M2.7-1`: M2.7 Config (`H1 medium`) & Config Validation Test
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Specified `milestone-2.7` in `docs/core/{milestone,roadmap}.md`; added `configs/m27_dev_h1_haiku_medium.json` matching `configs/m26_dev_h1_haiku_b5plus.json` on all fields except `agent_llm_args.reasoning_effort="medium"` and `budget.max_run_cost_usd="2.00"`; added single-variable parity validation test in `tests/test_budget_and_config.py`; verified zero changes to `src/agent_core/`, `ruff format --check src tests`, `ruff check src tests`, and `34/34` offline `pytest` pass.
- **Scope:**
  - Specify `milestone-2.7` in `docs/core/milestone.md` and add `M2.7` (`in_progress`) to `docs/core/roadmap.md`.
  - Add `configs/m27_dev_h1_haiku_medium.json` copied identically from `configs/m26_dev_h1_haiku_b5plus.json` except `agent_llm_args.reasoning_effort="medium"` and `budget.max_run_cost_usd="2.00"`.
  - Add a lightweight config validation test in `tests/test_budget_and_config.py` verifying field-by-field parity with `configs/m26_dev_h1_haiku_b5plus.json` on all fields except `agent_llm_args.reasoning_effort` and `budget.max_run_cost_usd`.
- **Acceptance Criteria:** `M2.7-1-01` (`configs/m27_dev_h1_haiku_medium.json` differs from `m26_dev_h1_haiku_b5plus.json` only in `reasoning_effort="medium"` and `max_run_cost_usd="2.00"`), `M2.7-1-02` (`ruff format --check src tests`, `ruff check src tests`, and `pytest -v` pass with zero changes to `src/agent_core/`).
- **Durable Evidence:** `configs/m27_dev_h1_haiku_medium.json`, `tests/test_budget_and_config.py`, `docs/core/{milestone,roadmap}.md`.

### `M2.7-2`: `H1 (medium)` Dev Evaluation, Report & Sample Manifest
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Verified OpenRouter models (`--check-models-only`); executed `configs/m27_dev_h1_haiku_medium.json` on all `20` `dev` tasks (`3/20` [`15.0%`] `pass^1`, `66.99%` macro / `60.59%` micro doc recall, `1/20` `max_turns` hit on `task_088`, `0/0` direct/un-unlocked tool errors, `13/12` guard triggers/recovered with `0` false blocks, `87.24s` p50 / `168.37s` p95 latency, `23,382,207` tokens, `93.15%` cache hit rate, `5` tasks / `53` turns `≥100k` long-context warnings, `$1.083536` actual billed USD vs. `$2.628991` uncached estimate); `0/4` multi-step near-miss tasks (`task_073`, `task_087`, `task_090`, `task_092`) closed; published `docs/m27_reasoning_effort_check.md` recommending `low` freeze (`H1` + `H0`) for M3 and saved sanitized sample manifest `artifacts/samples/m27_dev_h1_haiku_medium_manifest.sample.json`.
- **Scope:**
  - Execute `configs/m27_dev_h1_haiku_medium.json` on the `20` `dev` tasks (using `--resume-dir` if any transient `429` occurs).
  - Run `eval_harness.diagnostics` and inspect per-task traces against `H1 (low)` (`m26_dev_h1_haiku_b5plus`) and `H0 (low)` (`m26_dev_h0_haiku_baseline`).
  - Save sanitized sample manifest under `artifacts/samples/m27_dev_h1_haiku_medium_manifest.sample.json`.
  - Publish `docs/m27_reasoning_effort_check.md` with:
    - Side-by-side table: `H0 (low)` vs. `H1 (low)` vs. `H1 (medium)` (`pass^1` raw & %, doc recall, `max_turns` hits, direct/un-unlocked errors, guard triggers/recoveries/false blocks, p50/p95 latency, total tokens, cache hit rate %, `≥100k` turn warnings, actual OpenRouter billed USD cost vs. uncached estimate).
    - Per-task flip table (`H1 low` vs. `H1 medium`), explicitly noting near-miss tasks (`task_017`, `task_073`, `task_087`, `task_090`, `task_092`).
    - Clear M3 freeze recommendation based on the hard-stop rule (recommend `medium` only if `H1 (medium)` clearly improves `pass^1` at acceptable cost/latency; otherwise freeze `low`).
- **Acceptance Criteria:** `M2.7-2-01` (all `20` `dev` tasks completed within `$2.00` run cap), `M2.7-2-02` (`docs/m27_reasoning_effort_check.md` and sanitized sample manifest published).
- **Durable Evidence:** `docs/m27_reasoning_effort_check.md`, `artifacts/samples/m27_dev_h1_haiku_medium_manifest.sample.json`.

### `M2.7-3`: Milestone 2.7 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `done`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconciled `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M2.7 results (`H1 medium` vs. `H1 low` and `low` freeze decision for M3), purged `.sdd/active/milestone-2.7/`, confirmed zero changes to `src/agent_core/`, and confirmed `ruff format --check src tests`, `ruff check src tests`, and `34/34` offline `pytest` pass.
- **Scope:** Reconcile `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M2.7 results, purge `.sdd/active/milestone-2.7/`, and confirm all quality gates pass.
- **Acceptance Criteria:** `M2.7-3-01` (canonical docs reconciled, ephemeral state purged, quality gates green).
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap,architecture}.md`, `README.md`.
