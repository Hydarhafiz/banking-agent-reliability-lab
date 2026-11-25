# M0 Benchmark Audit — `tau2-bench` `v1.0.1` (`banking_knowledge`)

**Pinned Version:** `sierra-research/tau2-bench` tag `v1.0.1`  
**Verified Commit SHA:** `fc0055dc4e0a316c3f83133267fbd6faaa770992`  
**Audit Policy:** All findings below are documented strictly for reproducibility. Upstream `tau2-bench` source and data files are NOT patched.

---

## 1. Domain Inventory (`v1.0.1`)

- **Tasks:** **97** tasks in `data/tau2/domains/banking_knowledge/tasks/task_*.json` (and 97 entries in `tasks.json`; `tasks_voice.json` holds voice simulation preset configs).
- **Knowledge Documents:** **698** policy/procedure JSON documents in `data/tau2/domains/banking_knowledge/documents/`.
- **Referential Integrity:** `0` missing `required_documents` references across all 97 `tasks/task_*.json` files.
- **Retrieval Mode (M0):** `bm25` (`KnowledgeToolsWithKBSearch` + `KBSearchMixin`, providing `KB_search` backed by `rank_bm25` over all 698 documents).
- **Reward Basis Distribution across 97 Tasks:**
  - `["DB"]`: 87 tasks
  - `["ACTION"]`: 9 tasks
  - `["DB", "NL_ASSERTION"]`: 1 task (note: `NLAssertionsEvaluator` defaults to `DEFAULT_LLM_NL_ASSERTIONS = "gpt-4.1-2025-04-14"` in `tau2/config.py`)

---

## 2. How Grading Works in `tau2-bench` `v1.0.1`

Grading in `evaluate_simulation()` (`src/tau2/evaluator/evaluator.py`) runs in two stages:

1. **Termination Gate:** If `simulation.termination_reason` is anything other than `AGENT_STOP` or `USER_STOP` (for example `MAX_STEPS`, `TOO_MANY_ERRORS`, `TIMEOUT`, or `AGENT_ERROR`), the simulation automatically receives `reward = 0.0`.
2. **Criteria Multiplication (`reward_basis`):** For each basis in `task.evaluation_criteria.reward_basis`, the corresponding evaluator computes a binary/component score and multiplies them together:
   - **`DB` (`EnvironmentEvaluator` in `src/tau2/evaluator/evaluator_env.py`):** Replays `task.initial_state` + the predicted message trajectory into a fresh `predicted_environment`, replays `task.initial_state` + `evaluation_criteria.actions` into a `gold_environment`, and compares SHA-256 hashes of both the agent database (`get_db_hash()`) and user database (`get_user_db_hash()`). For `banking_knowledge`, calling a discoverable agent tool via `call_discoverable_agent_tool` writes a record to the `agent_discoverable_tools` DB table for state-mutating tools and allowlisted read tools (see #574 below).
   - **`ACTION` (`ActionEvaluator` in `src/tau2/evaluator/evaluator_action.py`):** Verifies that every expected action in `evaluation_criteria.actions` matches a `ToolCall` (`gold_action.compare_with_tool_call`) in the predicted trajectory.
   - **`COMMUNICATE` (`CommunicateEvaluator` in `src/tau2/evaluator/evaluator_communicate.py`):** Case-insensitive substring check of `communicate_info` strings against assistant text messages (unused by `banking_knowledge` tasks in `v1.0.1`).
   - **`NL_ASSERTION` (`NLAssertionsEvaluator` in `src/tau2/evaluator/evaluator_nl_assertions.py`):** LLM-judge evaluation of `nl_assertions` (used by 1 of 97 tasks).

---

## 3. Known Upstream Issues Audited Against `v1.0.1`

### Issue #574 (`list_discoverable_agent_tools` / reference-derived read logging)
- **What `v1.0.1` does:** `KnowledgeTools.list_discoverable_agent_tools()` (`src/tau2/domains/banking_knowledge/tools.py:703-716`) queries the `agent_discoverable_tools` DB table for tools already called during the run; it does **not** enumerate uncalled tools from the reference trajectory.
- **Remaining reference coupling in `v1.0.1`:** `src/tau2/runner/build.py:310-352` defines `_derive_read_log_allowlist(task)`, which extracts `call_discoverable_agent_tool` names from `task.evaluation_criteria.actions` and passes them as `read_log_allowlist` to `get_environment(...)`. In `tools.py:692-698`, `call_discoverable_agent_tool` writes a record to `agent_discoverable_tools` only if the underlying tool mutates state OR its name is in `_read_log_allowlist`.
- **Impact & Policy:** While uncalled reference tools are not leaked upfront in `v1.0.1`, whether a read-only discoverable tool appears in `list_discoverable_agent_tools()` (and in the DB hash) is still conditioned on the task's golden trajectory allowlist. Our harness passes `read_log_allowlist` via `tau2`'s standard `_derive_read_log_allowlist(task)` path when building `banking_knowledge` environments so evaluation matches `v1.0.1` semantics without patching upstream code.

### Issue #599 (Task-file mismatches in `banking_knowledge`)
- **Confirmed present in `v1.0.1`:** `data/tau2/domains/banking_knowledge/` contains two parallel task representations: `tasks/task_*.json` (loaded at runtime by `banking_knowledge.environment.get_tasks()` via `KNOWLEDGE_TASK_SET_PATH`) and `tasks.json` (referenced by scripts like `scripts/recombine_rewards.py` and `scripts/view_simulations.py`).
- **Observed differences:** Both contain 97 task IDs, but **13 tasks** differ between `tasks/task_*.json` and `tasks.json`: `task_027`, `task_046`, `task_048`, `task_053`, `task_056`, `task_061`, `task_062`, `task_081`, `task_083`, `task_084`, `task_085`, `task_088`, and `task_102`. The differing keys are `required_documents` (7 tasks), `user_scenario` (4), `evaluation_criteria` (4), `description` (2), and `user_tools` (1).
- **Impact & Policy:** We do not patch `tasks.json` or `tasks/task_*.json`. All split generation and evaluation runs use `tau2`'s runtime loader (`tasks/task_*.json` via `get_tasks("banking_knowledge")`) as the single source of truth.

---

## 4. Deterministic Task Split & Firewall (`configs/task_splits.json`)

- **Seed:** `42` (`random.Random(42)`).
- **Stratification Criteria:** Canonical `task_id` sort, then proportional stratified sampling by `(sorted reward_basis, action_count complexity tier)` where `simple` is `<= 3` actions, `medium` is `4..8`, and `complex` is `>= 9`.
- **Split Allocation (from 97 total tasks):**
  - `held_out`: **30** tasks (frozen; blocked at runtime by `HeldOutFirewallError` in `src/eval_harness/splits.py` and `src/eval_harness/config.py`).
  - `dev`: **20** tasks (disjoint from `held_out`, used for M1+ diagnostics and tuning).
  - `smoke`: **5** tasks drawn strictly from `dev` (`task_034`, `task_045`, `task_065`, `task_088`, `task_098`).
