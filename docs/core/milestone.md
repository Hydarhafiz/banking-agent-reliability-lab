# Active Milestone — `milestone-3`

**Title:** Frozen Held-Out Evaluation (`H0` vs. `H2`, 30 Tasks × 4 Trials) & Portfolio Case Study  
**Status:** `done`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M3 Scientific Rules
1. **100% Frozen `src/agent_core/`:** Do NOT edit any file inside `src/agent_core/` (no prompt tweaks, no guardrail regex tweaks—document edge cases like prose `"now"` timestamps as known limitations). Record the exact git SHA of `src/agent_core/` (`d5a87ac4123ca7dabf73c2069d636ea63145ff92` tree SHA / `d428b861dc676d6d1581a105c0bea62e1`... verified via `git`) in both M3 manifests.
2. **Explicit, Audited Held-Out Firewall Unlock:**
   - Keep `HeldOutFirewallError` enabled by default across `splits.py`, `config.py`, `runner.py`, and `diagnostics.py` so accidental dev/tuning commands still fail safely.
   - Require BOTH `allow_held_out_eval: true` in frozen M3 configs only AND `--confirm-frozen-held-out-eval` CLI flag to execute or analyze `split="held_out"`.
   - Never tune or re-run after inspecting `held_out` failures. M3 is a single frozen evaluation.
3. **Trial-Level Resumability & Budget Safety:**
   - Multi-trial runs (`num_trials=4`) use deterministic per-trial seeds (`seed + trial_idx`: `42, 43, 44, 45`), persist per-trial traces (`traces/{task_id}__trial_{trial_idx}.json`), and resume cleanly at `(task_id, trial_idx)` granularity via `--resume-dir`.
   - Verify `ensure_qwen_embeddings_cache` hits `data/.embeddings_cache/` with zero unnecessary re-indexing before launching `H2`.
   - Enforce `max_run_cost_usd = "5.00"` initially per arm (updated for `H0` to `"6.00"` after `H0` reached `$5.006057` at `110/120` due to `21` `>=100k` long-context runs, with user approval; `H2` remains `"5.00"`).
   - Keep `tests/test_architecture_boundary.py` passing.

---

## Feature Contracts

### `M3-1`: Frozen Held-Out Plumbing, Multi-Trial Resumability, Extended Diagnostics & M3 Configs
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Added audited held-out unlock (`allow_held_out_eval: true` + `--confirm-frozen-held-out-eval`) while preserving `HeldOutFirewallError` by default across `splits.py`, `config.py`, `runner.py`, and `diagnostics.py`; upgraded `manifest.py` and `runner.py` for deterministic per-trial seeds (`seed + trial_idx`), per-trial traces (`traces/{task_id}__trial_{trial_idx}.json`), `(task_id, trial_idx)` resumability via `--resume-dir`, and `src/agent_core/` git SHA provenance; extended `diagnostics.py` with `pass^1`..`pass^4`, `at_least_1_of_4`, 95% Wilson CIs, `reward_basis` breakdown, expected-action completion rate (internal diagnostic metric), execution hygiene, guardrail trigger/recovery/unrecovered tracking, latency/cache/long-context, mean/successful simulation cost, and `--compare-run-dir`; added frozen configs `configs/m3_held_out_h{0_baseline,2_dense_guarded}.json` (`max_run_cost_usd="5.00"`). Verified zero `src/agent_core/` changes, `ruff format --check src tests`, `ruff check src tests`, and `42/42` offline `pytest` pass.
- **Scope:**
  - Upgrade `splits.py`, `config.py`, `manifest.py`, and `runner.py` to support explicit audited `held_out` unlock (`allow_held_out_eval: true` in frozen M3 configs only + `--confirm-frozen-held-out-eval`), `src/agent_core/` git SHA provenance in `RunManifest`, deterministic per-trial seeds (`seed + trial_idx`), per-trial trace files (`traces/{task_id}__trial_{trial_idx}.json`), and `(task_id, trial_idx)` resumability via `--resume-dir`.
  - Extend `diagnostics.py` (with `--confirm-frozen-held-out-eval` and `--compare-run-dir`) to compute multi-trial `pass^1`..`pass^4` (`tau2-bench` combinatorial formula), `at_least_1_of_4`, 95% Wilson CIs for `pass^1` and `pass^4`, paired task-level comparison (`H0` vs. `H2`), `reward_basis` (`DB` vs. `ACTION`) outcome breakdown, mean/median expected-action completion rate (clearly labeled internal diagnostic metric, NOT a pass score), simulation-level execution hygiene & guardrail trigger/recovery/unrecovered metrics, macro/micro doc recall, latency/tokens/cache/long-context metrics, mean cost per attempted simulation, and actual cost per successful simulation.
  - Add frozen configs `configs/m3_held_out_h0_baseline.json` and `configs/m3_held_out_h2_dense_guarded.json` (`split="held_out"`, `num_trials=4`, `seed=42`, `max_run_cost_usd="5.00"`, `allow_held_out_eval=true`).
  - Add comprehensive offline `pytest` tests covering firewall default-block & explicit unlock, `(task_id, trial_idx)` seeding & resumability, `pass^1`..`pass^4`, `at_least_1_of_4`, Wilson CI, partial action completion rate, cost-per-successful-simulation math, and M3 config parity.
- **Non-Goals:** Zero changes inside `src/agent_core/` or `vendor/tau2-bench/`; no live API calls in `M3-1`.
- **Acceptance Criteria:** `M3-1-01` (firewall blocks by default and unlocks only with both config `allow_held_out_eval=true` and CLI `--confirm-frozen-held-out-eval`), `M3-1-02` (multi-trial deterministic seeding `42..45`, per-trial trace persistence, and `(task_id, trial_idx)` resumability), `M3-1-03` (`diagnostics.py` computes all 4 multi-trial metric groups accurately), `M3-1-04` (`ruff format --check src tests`, `ruff check src tests`, and `pytest -v` including `test_architecture_boundary.py` pass with zero `src/agent_core/` edits).
- **Durable Evidence:** Updated `src/eval_harness/{splits,config,manifest,runner,diagnostics}.py`, `configs/m3_held_out_h{0_baseline,2_dense_guarded}.json`, `tests/test_{budget_and_config,diagnostics_and_runner,task_splits}.py`, `docs/core/{milestone,roadmap}.md`.

### `M3-2`: Frozen Held-Out Execution (`H0` vs. `H2`, 30 Tasks × 4 Trials) & Portfolio Case Study
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Verified `ensure_qwen_embeddings_cache` disk hit (`698` docs, `$0`) and `--check-models-only`; executed frozen `H0` (`120/120` clean after raising cap to `$6.00` with user approval and `--resume-dir`, `15/120` [`12.50%`] `pass^1`, `1/30` [`3.33%`] `pass^4`, `$5.274780` manifest / `$5.473458` incl. retries, `$0.351652` per success) and frozen `H2` (`120/120` in one pass with `0` errors, `21/120` [`17.50%`] `pass^1`, `2/30` [`6.67%`] `pass^4`, `10/30` [`33.33%`] `>=1/4`, `126/126` [`100.0%`] guard recoveries with `0` false blocks, `0/0` leaked direct/un-unlocked errors, `$3.829694` billed, `$0.182366` per success [`-48.1%`]); published [`docs/m3_held_out_evaluation.md`](../m3_held_out_evaluation.md) and sanitized sample manifests under `artifacts/samples/`.
- **Scope:**
  - Verify `ensure_qwen_embeddings_cache` cache hit (`cache_hit=True`) and `--check-models-only` without spending tokens.
  - Execute `configs/m3_held_out_h0_baseline.json` (`120` simulations) and then `configs/m3_held_out_h2_dense_guarded.json` (`120` simulations) in order, using `--confirm-frozen-held-out-eval` and `--resume-dir` on any transient HTTP/429 errors until all `120` simulations per arm are accounted for.
  - Run offline `diagnostics.py --confirm-frozen-held-out-eval` comparing `H0` vs. `H2`.
  - Publish portfolio case study `docs/m3_held_out_evaluation.md` and sanitized sample manifests under `artifacts/samples/`.
- **Acceptance Criteria:** `M3-2-01` (all `120` simulations per arm accounted for within `$5.00` per-arm cap and `$20.00` cumulative ceiling), `M3-2-02` (`docs/m3_held_out_evaluation.md` and `artifacts/samples/m3_*.sample.json` published with all 4 metric groups, 30-task trial grid, failure themes/known limitations, and honest verdict).
- **Durable Evidence:** `docs/m3_held_out_evaluation.md`, `artifacts/samples/m3_held_out_*_manifest.sample.json`, `docs/core/milestone.md`.

### `M3-3`: Milestone 3 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `done`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconciled `README.md` (verified M3 headline table and full `M0 → M3` progression table) and `docs/core/{milestone,roadmap,architecture}.md`; purged `.sdd/active/milestone-3/`; verified `src/agent_core/` remained 100% untouched since M2.6 (`d5a87ac4123ca7dabf73c2069d636ea63145ff92`), and confirmed `ruff format --check src tests`, `ruff check src tests`, and `42/42` `pytest -v` pass.
- **Scope:** Reconcile `README.md` (verified M3 numbers and full `M0 → M1 → M2 → M2.5 → M2.6 → M2.7 → M2.8 → M3` progression table), `docs/core/{milestone,roadmap,architecture}.md`; purge `.sdd/active/milestone-3/`; verify zero changes to `src/agent_core/` and all quality gates green.
- **Acceptance Criteria:** `M3-3-01` (canonical docs reconciled, ephemeral state purged, `ruff` and `pytest -v` green).
- **Durable Evidence:** `README.md`, `docs/core/{milestone,roadmap,architecture}.md`.
