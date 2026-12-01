# Active Milestone — `milestone-2.6`

**Title:** Model Upgrade (`Claude Haiku 5.5`) + Ungrounded-Timestamp Guard (`dev` Split)  
**Status:** `done`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M2.6 Rules & Control Variables
- **Zero Overfitting / Zero Hardcoded Banking Rules:** Never mention banking document IDs, banking policy text, or hardcoded banking tool names (`log_verification`, `get_current_time`, etc.) anywhere in `src/agent_core/`. All guardrails must remain 100% domain-agnostic.
- **Fixed Control Variables:** Keep `agent_llm="openrouter/anthropic/claude-haiku-5.5"` (with `agent_temperature=None` and identical calibrated `agent_llm_args` across `H0` and `H1`), `user_llm="openrouter/openai/gpt-4.1-mini"` (`temperature=0.0`, `validate_communication=False`), `retrieval_config="bm25"`, `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, and `orchestrator_max_steps=200`. Precheck uses `max_run_cost_usd="1.00"` (`task_034`, `task_058`); `H0` and `H1` each use `max_run_cost_usd="3.00"`.
- **Strict `held_out` Firewall:** Run ONLY on the 2-task precheck (`task_034`, `task_058`) and the `20` `dev` tasks. Never touch, run, or inspect any of the `30` `held_out` tasks.
- **Architecture Boundary:** Keep `src/agent_core/` free of any `tau2` or `eval_harness` imports (`tests/test_architecture_boundary.py` must stay green).

---

## Feature Contracts

### `M2.6-1`: Canonical M2.6 Specs & Architecture Update
- **Type:** `planning`
- **Status:** `done`
- **Route:** `["architect-planner"]`
- **Scope:** Replace completed `milestone-2.5` spec in `docs/core/milestone.md` with `milestone-2.6` feature contracts (`M2.6-1` through `M2.6-4`), add `M2.6` (`in_progress`) to `docs/core/roadmap.md`, record `anthropic/claude-haiku-5.5` in `docs/core/planning-sources.md`, and update `docs/core/architecture.md` with `agent_temperature: float | None`, `agent_llm_args`, thinking-block/prefill-safe `LiteLLMClient`, 100k context pricing warning, and `ungrounded_timestamp_guard`.
- **Acceptance Criteria:** `M2.6-1-01` (feature contracts and strict M2.6 rules defined), `M2.6-1-02` (`architecture.md`, `roadmap.md`, and `planning-sources.md` aligned with M2.6 plan).
- **Durable Evidence:** `docs/core/{milestone,roadmap,architecture,planning-sources}.md`.

### `M2.6-2`: `Claude Haiku 5.5` Support, Long-Context Warning & Ungrounded-Timestamp Guard
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Added `agent_temperature: float | None` and `agent_llm_args` across `config.py`, `litellm_client.py`, `manifest.py`, and `runner.py` (omitting `temperature`/`top_p`/`top_k` when `agent_temperature=None`, forwarding reasoning parameters past `drop_params=True`, parsing thinking/reasoning content blocks safely, stripping trailing assistant prefills, and logging `>= 100,000` prompt-token long-context warnings); parsed `long_context_threshold_tokens` and `supported_parameters` in `openrouter.py`; implemented domain-agnostic `ungrounded_timestamp_guard` in `types.py`/`guardrails.py`/`baseline_agent.py`; added `configs/m26_*.json` and offline tests; `ruff format/check` and `33/33` offline `pytest` pass.
- **Scope:**
  1. **`Claude Haiku 5.5` Client & Config Support (`litellm_client.py`, `config.py`, `openrouter.py`, `manifest.py`, `runner.py`):**
     - Support `agent_temperature: float | None` in `RunConfig` and `LiteLLMClient` so `agent_temperature=None` omits `temperature`, `top_p`, and `top_k` completely from the LiteLLM payload (while preserving `temperature=0.0` default when omitted in legacy configs).
     - Support optional `agent_llm_args` (e.g., `{"reasoning_effort": "medium"}`) and preserve reasoning parameters past LiteLLM's `drop_params=True` when OpenRouter supports them.
     - Extract text/tool calls safely from responses containing thinking/reasoning content blocks without crashing or misclassifying empty text alongside tool calls; never send a trailing assistant prefill message.
     - Log a warning in manifests (and stdout) if any single turn's prompt tokens reach `100,000` (Haiku 5.5's long-context pricing tier), and capture `agent_temperature` / `agent_llm_args` in `RunManifest`.
  2. **Domain-Agnostic Ungrounded-Timestamp Guard (`src/agent_core/guardrails.py`, `types.py`, `baseline_agent.py`):**
     - Add toggleable `ungrounded_timestamp_guard: bool = False` to `AgentFeatureConfig`.
     - Dynamically inspect active `ToolSpec`s for a read-only tool with no required parameters whose name or description indicates fetching the current time/clock; remain inactive if none exists.
     - Track whether that clock tool has succeeded in the session plus timestamp-like strings observed in user messages and prior non-error tool outputs.
     - Block any state-changing (`mutates_state=True`) tool call containing an ungrounded timestamp argument when the clock tool has not been called and the timestamp did not appear in prior user messages or tool outputs, returning the exact recovery guidance and logging under `guard_type="ungrounded_timestamp"`.
  3. **M2.6 Configs & Offline Tests:**
     - Add `configs/m26_haiku_precheck.json`, `configs/m26_dev_h0_haiku_baseline.json`, and `configs/m26_dev_h1_haiku_b5plus.json`.
     - Add offline `pytest` unit tests for `agent_temperature=None` param omission, thinking-block response parsing, trailing assistant prefill prevention, 100k context warning, `ungrounded_timestamp_guard` (blocking, clock-tool unlock, user/tool-output grounding, inactive without clock tool), config validation, and `test_architecture_boundary.py`.
- **Acceptance Criteria:** `M2.6-2-01` (Haiku 5.5 params/thinking/prefill/warning verified offline), `M2.6-2-02` (`ungrounded_timestamp_guard` domain-agnostic detection, tracking, and blocking verified offline), `M2.6-2-03` (M2.6 configs validated and `ruff format --check`, `ruff check`, `pytest` green).
- **Durable Evidence:** `src/agent_core/*`, `src/eval_harness/*`, `configs/m26_*.json`, `tests/test_*.py`.

### `M2.6-3`: Haiku 5.5 Precheck, `H0` vs. `H1` Dev Runs & Upgrade Report
- **Type:** `verification-only`
- **Status:** `done`
- **Route:** `["tdd-loop"]`
- **Outcome:** Verified `openrouter/anthropic/claude-haiku-5.5` (`--check-models-only`); calibrated `reasoning_effort="low"` + OpenRouter Anthropic `cache_control` on `task_034` & `task_058` (`$0.110189`, `90.88%` cache hit rate); executed `H0` (`3/20` [`15.0%`], `54.99%` macro recall, `0/20` max-turns, `1/1` tool errors, `13.23M` tokens, `90.84%` cache, `$0.565327` billed) and `H1` (`2/20` [`10.0%`], `48.68%` macro recall, `0/20` max-turns, `0/0` tool errors, `22/22` recovered, `0` false blocks, `14.36M` tokens, `92.08%` cache, `$0.521636` billed) on `20` `dev` tasks; published `docs/m26_haiku_upgrade_report.md` recommending `H1` freeze (optionally paired with `H0`) for M3 and saved sanitized sample manifests under `artifacts/samples/`. Total M2.6 actual OpenRouter spend: `$1.812446` USD.
- **Scope:**
  - Verify `openrouter/anthropic/claude-haiku-5.5` and `openrouter/openai/gpt-4.1-mini` via `--check-models-only`.
  - Run 2-task precheck (`configs/m26_haiku_precheck.json`, `task_034`, `task_058`, `max_run_cost_usd=$1.00`) to confirm zero `400` errors, cache hits, and acceptable cost/latency (switching to `reasoning_effort="low"` on precheck if `medium` exceeds `$0.15/task` or is overly slow).
  - Run `H0` (`configs/m26_dev_h0_haiku_baseline.json`, all guardrails/prompt additions OFF) and `H1` (`configs/m26_dev_h1_haiku_b5plus.json`, `B1` Python-only guards + refined `B2` search-loop breaker + `ungrounded_timestamp_guard` ON, `tool_protocol_grounding` OFF) on all `20` `dev` tasks (`max_run_cost_usd=$3.00` each).
  - Run `eval_harness.diagnostics` on both runs, publish `docs/m26_haiku_upgrade_report.md` (with `B0_40 (Qwen)` vs. `B5 (Qwen)` vs. `H0 (Haiku Baseline)` vs. `H1 (Haiku B5+)` comparison table, `H0` vs. `H1` per-task flip table, failure summary, and M3 freeze recommendation + projected M3 cost), and save sanitized sample manifests under `artifacts/samples/`.
- **Acceptance Criteria:** `M2.6-3-01` (model check, precheck, `H0`, and `H1` completed within budget on `dev` split), `M2.6-3-02` (`docs/m26_haiku_upgrade_report.md` and sanitized sample manifests committed).
- **Durable Evidence:** `docs/m26_haiku_upgrade_report.md`, `artifacts/samples/m26_*.sample.json`.

### `M2.6-4`: Milestone 2.6 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `done`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconciled `docs/core/{milestone,roadmap}.md` and `README.md` with verified M2.6 code, tests, and dev-split evaluation metrics (`H0` vs. `H1`), purged `.sdd/active/milestone-2.6/` state, and confirmed `ruff format --check`, `ruff check`, and `33/33` offline `pytest` pass.
- **Acceptance Criteria:** `M2.6-4-01` (canonical docs reconciled, ephemeral state purged, quality gates green).
- **Durable Evidence:** Updated `docs/core/{milestone,roadmap}.md`, `README.md`.
