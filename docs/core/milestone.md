# Active Milestone — `milestone-2.8`

**Title:** Haiku Retrieval Ceiling & OpenRouter Dense/Hybrid Retrieval Check (`dev` Split)  
**Status:** `done`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M2.8 Rules
1. **Zero Changes to `src/agent_core/`:** Keep the frozen M2.6 agent and guardrails identical (no prompt tweaks, no guardrail tweaks, zero hardcoded banking docs or rules). `tests/test_architecture_boundary.py` must stay green.
2. **Strict `held_out` Firewall:** Run ONLY on the `20` `dev` tasks (`num_trials=1`, `seed=42`). Never touch `held_out`.
3. **Fixed Control Variables:** Keep `agent_llm="openrouter/anthropic/claude-haiku-5.5"` (`agent_temperature=null`, `agent_llm_args={"reasoning_effort": "low"}`, OpenRouter Anthropic `cache_control` ON), `user_llm="openrouter/openai/gpt-4.1-mini"` (`temperature=0.0`, `validate_communication=False`), `max_turns=40`, `orchestrator_max_steps=200`, and `H1` guardrails ON (`direct_unknown_tool`, `un_unlocked_discoverable_tool`, `duplicate_mutating_call`, `duplicate_search_blocker`, backoff `consecutive_search_cap=4` with `search_cap_backoff_blocks=2`, `ungrounded_timestamp_guard=true`, `tool_protocol_grounding=false`).
4. **No Rerankers or OpenAI Embeddings, No Upstream Patching:** Do NOT use `*_reranker` or `openai_embeddings*`; allow only `OPENROUTER_API_KEY`-backed configs built into `tau2-bench v1.0.1` (`qwen_embeddings`, `qwen_embeddings_grep`) plus existing `bm25`, `bm25_grep`, and `golden_retrieval`. Do NOT patch upstream `tau2-bench`.
5. **Step 1 Gate Check:**
   - **STOP GATE:** If `H1 + golden_retrieval` passes **`<= 5 / 20` (`<= 25%`)**, **STOP after Step 1** and do NOT run Step 2 (`qwen_embeddings` / `qwen_embeddings_grep`).
   - **GO GATE:** Run Step 2 (`H2` `qwen_embeddings` and `H3` `qwen_embeddings_grep`) ONLY if `H1 + golden_retrieval` passes **`>= 6 / 20` (`>= 30%`)**.

---

## Feature Contracts

### `M2.8-1`: Dense Retrieval Plumbing, Step 1 Oracle Config & Offline Validation
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Specified `milestone-2.8` in `docs/core/{milestone,roadmap}.md`; verified `tau2-bench v1.0.1` `qwen_embeddings` / `qwen_embeddings_grep` OpenRouter (`qwen3-embedding-8b`, `OPENROUTER_API_KEY`, `data/.embeddings_cache`) and `diagnostics.py` `ID:` recall parsing; gitignored `data/.embeddings_cache/`; added `qwen_embeddings` and `qwen_embeddings_grep` to `SUPPORTED_RETRIEVAL_CONFIGS` in `src/eval_harness/config.py`; added `configs/m28_dev_h1_oracle_golden.json` (`diagnostic_oracle`, `max_run_cost_usd="2.00"`); added offline validation/isolation/recall tests (`ruff format --check src tests`, `ruff check src tests`, and `36/36` `pytest -v` green with zero `src/agent_core/` changes).
- **Scope:**
  - Specify `milestone-2.8` in `docs/core/milestone.md` and insert `M2.8` (`in_progress`) before `M3` in `docs/core/roadmap.md`.
  - Pre-check `tau2-bench v1.0.1` dense retrieval plumbing (`qwen_embeddings` / `qwen_embeddings_grep` routing via `OPENROUTER_API_KEY` and caching document embeddings under `data/.embeddings_cache`) and `src/eval_harness/diagnostics.py` document-ID recall extraction.
  - Add `data/` to `.gitignore` so disk-cached `tau2` embeddings remain untracked.
  - Add `"qwen_embeddings"` and `"qwen_embeddings_grep"` to `SUPPORTED_RETRIEVAL_CONFIGS` in `src/eval_harness/config.py` (continuing to reject `*_reranker` and `openai_embeddings*`).
  - Add `configs/m28_dev_h1_oracle_golden.json` (`retrieval_config="golden_retrieval"`, `role="diagnostic_oracle"`, `max_run_cost_usd="2.00"`, all other fields identical to `configs/m26_dev_h1_haiku_b5plus.json`).
  - Add offline `pytest` coverage verifying M2.8 config validation, `diagnostic_oracle` enforcement, `task=None` isolation for `qwen_embeddings*`, and `KB_search` / `grep` document-ID recall extraction.
- **Acceptance Criteria:** `M2.8-1-01` (`qwen_embeddings` and `qwen_embeddings_grep` validated while `*_reranker` and `openai_embeddings*` remain blocked), `M2.8-1-02` (`configs/m28_dev_h1_oracle_golden.json` enforces `diagnostic_oracle` and matches `H1` controls), `M2.8-1-03` (`ruff format --check src tests`, `ruff check src tests`, and `pytest -v` pass with zero changes to `src/agent_core/`).
- **Durable Evidence:** `.gitignore`, `src/eval_harness/config.py`, `configs/m28_dev_h1_oracle_golden.json`, `tests/test_budget_and_config.py`, `tests/test_diagnostics_and_runner.py`, `docs/core/{milestone,roadmap}.md`.

### `M2.8-2`: Step 1 — Haiku Oracle Diagnostic (`golden_retrieval` on `H1 low`) & Gate Check
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Executed `configs/m28_dev_h1_oracle_golden.json` on all `20` `dev` tasks (`7/20` [`35.0%`] `pass^1` vs. `2/20` [`10.0%`] for `H1 bm25`, `0/20` `max_turns` hits, `0/0` direct/un-unlocked tool errors, `33/32` guard triggers/recovered with `0` false blocks, `50.37s` p50 / `110.39s` p95 latency, `6,374,654` tokens, `91.88%` cache hit rate, `0` `≥100k` turn warnings, `$0.271757` actual billed USD vs. `$0.862537` uncached estimate). 2×2 matrix vs. `H1 bm25`: `2` Passed Both (`task_004`, `task_034`), `5` Passed Golden Only (`task_017`, `task_029`, `task_058`, `task_073`, `task_098`), `13` Failed Both, `0` Passed BM25 Only. **GO GATE PASSED (`7/20 >= 6/20`)** — proceeding to Step 2 (`H2` `qwen_embeddings` & `H3` `qwen_embeddings_grep`). Saved `artifacts/samples/m28_dev_h1_oracle_golden_manifest.sample.json`.
- **Scope:**
  - Verify OpenRouter models (`--check-models-only`) and run `configs/m28_dev_h1_oracle_golden.json` on all `20` `dev` tasks (`--run-id m28_dev_h1_oracle_golden`, resuming via `--resume-dir` on transient `429` if needed).
  - Run `eval_harness.diagnostics` against `m26_dev_h1_haiku_b5plus` (`H1 bm25`) to build the 2×2 Oracle matrix and save sanitized sample manifest `artifacts/samples/m28_dev_h1_oracle_golden_manifest.sample.json`.
  - Evaluate the STOP/GO Gate (`<= 5/20` stops after Step 1; `>= 6/20` authorizes Step 2).
- **Acceptance Criteria:** `M2.8-2-01` (all `20` `dev` tasks complete within `$2.00` cap), `M2.8-2-02` (Oracle matrix and gate verdict recorded with sanitized sample manifest).
- **Durable Evidence:** `artifacts/samples/m28_dev_h1_oracle_golden_manifest.sample.json`, `docs/core/milestone.md`.

### `M2.8-3`: Step 2 (Gate-Conditional) Dense/Hybrid Runs (`H2`, `H3`) & Retrieval Report
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Added `configs/m28_dev_h2_dense.json` (`qwen_embeddings`) and `configs/m28_dev_h3_dense_grep.json` (`qwen_embeddings_grep`) with parity tests in `tests/test_budget_and_config.py`; added batched disk-cache pre-warming (`ensure_qwen_embeddings_cache` in `src/eval_harness/runner.py` + unit test in `tests/test_diagnostics_and_runner.py`, keeping `src/agent_core/` and upstream `tau2-bench` untouched) to avoid OpenRouter 429 limits when indexing all `698` KB docs (`21.84 MB` cached under `data/.embeddings_cache/`, `22` batches, `178,550` tokens, `$0.002237`); executed `H2` (`2/20` [`10.0%`], `62.23%` macro recall, `0` `≥100k` warnings, `20/20` guard recoveries, `$0.453232` LLM) and `H3` (`1/20` [`5.0%`], `54.04%` macro recall, `2` tasks / `12` turns `≥100k`, `17/17` guard recoveries, `$0.532163` LLM); saved sanitized sample manifests and published `docs/m28_retrieval_hypothesis_report.md` recommending `H2` (`qwen_embeddings`) vs. `H0` (`bm25`) for M3 (`~$6.11` projected).
- **Scope:**
  - **If Step 1 passes the GO Gate (`>= 6/20`):** add `configs/m28_dev_h2_dense.json` (`qwen_embeddings`) and `configs/m28_dev_h3_dense_grep.json` (`qwen_embeddings_grep`) with offline parity tests, execute both on the `20` `dev` tasks (logging `data/.embeddings_cache` creation), save sanitized sample manifests in `artifacts/samples/`, and publish `docs/m28_retrieval_hypothesis_report.md` with full side-by-side metrics (`H0`, `H1`, `H2`, `H3`, `Oracle`), per-task flip table, and M3 freeze recommendation.
  - **If Step 1 triggers the STOP Gate (`<= 5/20`):** skip `H2` and `H3` live runs and configs, and publish `docs/m28_retrieval_hypothesis_report.md` documenting the Step 1 Oracle verdict, 2×2 matrix, root-cause findings, and M3 recommendation.
- **Acceptance Criteria:** `M2.8-3-01` (gate strictly honored), `M2.8-3-02` (`docs/m28_retrieval_hypothesis_report.md` and applicable sample manifests published with all quality checks green).
- **Durable Evidence:** `docs/m28_retrieval_hypothesis_report.md`, applicable `configs/m28_dev_h{2,3}_*.json`, `tests/test_budget_and_config.py`, and `artifacts/samples/m28_*.sample.json`.

### `M2.8-4`: Milestone 2.8 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `done`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconciled `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M2.8 results (`Oracle` `7/20` [`35.0%`], `H2 qwen_embeddings` `2/20` [`10.0%`, `62.23%` macro recall, `0` `≥100k` turns, `$0.453232` LLM + `$0.002237` embed cache], `H3 qwen_embeddings_grep` `1/20` [`5.0%`, `54.04%` macro recall, `$0.532163`], total M2.8 spend `$1.259389`, and M3 freeze recommendation `H2` vs. `H0`), purged `.sdd/active/milestone-2.8/`, confirmed zero changes to `src/agent_core/`, and confirmed `ruff format --check src tests`, `ruff check src tests`, and `38/38` offline `pytest` pass.
- **Scope:** Reconcile `docs/core/{milestone,roadmap,architecture}.md` and `README.md` with verified M2.8 results, purge `.sdd/active/milestone-2.8/`, confirm zero changes to `src/agent_core/`, and confirm `ruff format --check src tests`, `ruff check src tests`, and `pytest -v` pass.
- **Acceptance Criteria:** `M2.8-4-01` (canonical docs reconciled, ephemeral state purged, quality gates green).
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap,architecture}.md`, `README.md`.
