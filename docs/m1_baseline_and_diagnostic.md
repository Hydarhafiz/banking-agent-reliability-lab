# Milestone 1 Baseline & Oracle Diagnostic Report (`dev` Split — 20 Tasks)

## Executive Summary
- **Baseline B0 (`bm25`):** **`1 / 20` (`5.0%`)** `pass^1`, mean required-document recall **`33.62%`** (`36.45%` micro), **`13 / 20`** tasks hit `max_turns=20`, total cost **`$0.448542`** USD.
- **Oracle Diagnostic (`golden_retrieval`, `role: "diagnostic_oracle"` — NOT a candidate system score):** **`4 / 20` (`20.0%`)** `pass^1`, total cost **`$0.339412`** USD.
- **Core Diagnosis:** Retrieval accounts for `3 / 19` B0 failures (`task_005`, `task_017`, `task_098` pass when required documents are inlined), while **`16 / 20` tasks fail even under `golden_retrieval`**. Across both `bm25` and `golden_retrieval`, the dominant bottlenecks are: (1) repetitive `KB_search` loops exhausting the 20-turn budget (`13/20` max-turn hits in B0), (2) low BM25 document recall (`33.62%`) and missed policy/tool names, and (3) discoverable-tool protocol & prerequisite errors (`10/20` tasks in Oracle and `2/20` in B0 called discoverable tools directly without `unlock_discoverable_agent_tool`/`call_discoverable_agent_tool`, plus un-unlocked calls and guessed `log_verification` timestamps).
- **`NL_ASSERTION` Judge Audit:** Verified `0` tasks in `dev`, `0` in `held_out`, and `0` in `smoke` use `NL_ASSERTION` (the single `["DB", "NL_ASSERTION"]` task in `tau2-bench v1.0.1` is in the unassigned pool). No OpenRouter judge routing changes were needed.
- **Total M1 Spend:** **`$0.859707`** USD across calibration (`$0.071753`) + B0 (`$0.448542`) + Oracle (`$0.339412`).

---

## 1. User Simulator Speed & Fidelity Calibration (`task_034`, `task_098`)

In M0, `openrouter/openai/gpt-5-nano` emitted 13k–26k completion tokens per task, causing 220s–279s latencies. We tested `reasoning_effort="low"` on `gpt-5-nano` first, then calibrated `openrouter/openai/gpt-4.1-mini` (`temperature=0.0`) after `gpt-5-nano` exhibited user-tool non-compliance.

| Task ID | Configuration | Latency (s) | User Completion Tokens | Passed | User Simulator Fidelity Verdict |
| --- | --- | ---: | ---: | --- | --- |
| `task_034` | M0 `gpt-5-nano` (default) | `220.02s` | `25,863` | Yes (`1.0`) | Called `request_human_agent_transfer` 2×, emitted `###TRANSFER###`. |
| `task_034` | M1 `gpt-5-nano` (`reasoning_effort="low"`) | `78.42s` (`-64.4%`) | `1,855` (`-92.8%`) | **No (`0.0`)** | **Rejected:** OpenRouter honored `"low"`, but user sim made **0** `request_human_agent_transfer` calls and volunteered `user_id=125` on turn 3 (agent still matched `transfer_to_human_agents`). |
| `task_034` | M1 `gpt-4.1-mini` (`validate_communication=True`) | `6.62s` | `114` | No (`0.0`) | `gpt-4.1-mini` emitted text + `request_human_agent_transfer` in one turn, triggering `tau2` strict `USER_ERROR` (`runner.py` previously set `validate_communication=True` instead of `tau2`'s `False` default). |
| `task_034` | **M1 `gpt-4.1-mini` (`validate_communication=False`)** | **`115.53s` (`-47.5%`)** | **`650` (`-97.5%`)** | **Yes (`1.0`)** | **Accepted:** Multi-turn script adherence, called `request_human_agent_transfer` cleanly, emitted `###TRANSFER###`. |
| `task_098` | M0 `gpt-5-nano` (default) | `279.18s` | `13,614` | No (`0.0`) | User sim role-flipped into an assistant on turns 23–31. |
| `task_098` | M1 `gpt-5-nano` (`reasoning_effort="low"`) | `147.45s` (`-47.2%`) | `2,414` (`-82.3%`) | Yes (`1.0`) | **Rejected:** Called `submit_referral`, but ignored `###STOP###` and role-flipped into an assistant for 3 turns until `max_turns=20`. |
| `task_098` | **M1 `gpt-4.1-mini` (`validate_communication=False`)** | **`70.61s` (`-74.7%`)** | **`300` (`-97.8%`)** | No (`0.0`) | **Accepted:** Followed customer script cleanly without role-flipping and emitted `###STOP###`; failure was purely genuine agent bugs (guessed timestamp + wrong account recommended). |

**Calibration Decision:** `openrouter/openai/gpt-4.1-mini` (`temperature=0.0`) paired with `Orchestrator(..., validate_communication=False)` (matching upstream `tau2-bench v1.0.1`'s `TextRunConfig.enforce_communication_protocol=False` default) cut user completion tokens by **97.5%–97.8%** and latency by **47.5%–74.7%** while preserving faithful customer tool use and `###STOP###` / `###TRANSFER###` termination.

---

## 2. Headline Comparison Table (`20` `dev` Tasks)

> [!IMPORTANT]
> `golden_retrieval` runs are tagged `role: "diagnostic_oracle"` because `tau2-bench` inlines each task's ground-truth `required_documents` into the prompt. Oracle scores are an **upper-bound diagnostic only** — never a candidate system score.

| Metric | `B0: bm25` (`candidate_eval`) | `Oracle: golden_retrieval` (`diagnostic_oracle`) |
| --- | ---: | ---: |
| **Run ID** | `m1_dev_b0_bm25` | `m1_dev_oracle_golden` |
| **Tasks Scheduled / Completed / Errored** | `20 / 20 / 0` | `20 / 20 / 0` |
| **Pass Count & `pass^1`** | **`1 / 20` (`5.0%`)** | **`4 / 20` (`20.0%`)** |
| **p50 / p95 Task Latency** | `108.95s` / `142.28s` (`100.66s` mean) | `99.09s` / `193.72s` (`115.06s` mean) |
| **Mean / p95 Tool Calls per Task** | `13.60` / `29.10` (`272` total) | `8.85` / `14.00` (`177` total) |
| **Agent Tokens (Prompt / Completion)** | `7,883,502` / `135,882` | `3,343,636` / `205,794` |
| **User Tokens (Prompt / Completion)** | `458,595` / `6,834` | `499,202` / `7,918` |
| **Total Tokens** | `8,484,813` | `4,056,550` |
| **Total / Mean USD Cost** | **`$0.448542`** / `$0.022427` | **`$0.339412`** / `$0.016971` |
| **`required_documents` Recall (Macro / Micro)** | **`33.62%`** / **`36.45%`** | `N/A` (inlined in system prompt) |
| **Tasks Hitting `max_turns=20`** | `13 / 20` | `5 / 20` |
| **Tasks w/ Duplicate Consecutive `KB_search`** | `2 / 20` | `0 / 20` |
| **Tasks w/ Direct Discoverable Tool Calls** | `2 / 20` | `10 / 20` |
| **Tasks w/ Un-unlocked Discoverable Calls** | `2 / 20` | `3 / 20` |

**M1 Spend Breakdown:** `m1_calibration_smoke` (`$0.026476`) + `m1_calibration_gpt41mini` (`$0.014118`) + `m1_calibration_gpt41mini_v2` (`$0.031159`) + `m1_dev_b0_bm25` (`$0.448542`) + `m1_dev_oracle_golden` (`$0.339412`) = **`$0.859707` USD**.

---

## 3. 2×2 Task Comparison Matrix (`bm25` vs. `golden_retrieval`)

| Outcome Quadrant | Count | Task IDs | Diagnostic Interpretation |
| --- | ---: | --- | --- |
| **Passed Both** (`bm25` + `golden`) | **1** | `task_034` | Solved reliably with or without golden docs. |
| **Passed `golden` Only** | **3** | `task_005`, `task_017`, `task_098` | **Pure Retrieval Bottleneck** — agent solves the task once the required policy docs are retrieved. |
| **Failed Both** | **16** | `task_004`, `task_029`, `task_037`, `task_044`, `task_045`, `task_046`, `task_049`, `task_058`, `task_065`, `task_073`, `task_075`, `task_087`, `task_088`, `task_090`, `task_092`, `task_096` | **Reasoning / Tool Protocol / Policy / Turn-Budget Bottleneck** — inlining golden docs alone is insufficient. |
| **Passed `bm25` Only** | **0** | *(none)* | Zero stochastic regressions from `bm25` to `golden_retrieval`. |

---

## 4. Per-Task Failure Taxonomy (All `19` Failed `B0: bm25` Tasks)

### Failure Label Summary

| Primary Failure Label | Count | Share of `19` Failures | Task IDs |
| --- | ---: | ---: | --- |
| `search_loop_max_turns` | **5** | `26.3%` | `task_017`, `task_058`, `task_065`, `task_073`, `task_096` |
| `retrieval_miss` | **5** | `26.3%` | `task_005`, `task_046`, `task_075`, `task_090`, `task_098` |
| `tool_protocol_error` | **4** | `21.1%` | `task_037`, `task_049`, `task_088`, `task_092` |
| `guessed_arg_or_skipped_read` | **3** | `15.8%` | `task_004`, `task_044`, `task_045` |
| `policy_misread` | **2** | `10.5%` | `task_029`, `task_087` |
| **Total Failed `B0` Tasks** | **19** | **100.0%** | — |

### Per-Task Failure Evidence

| Task ID | Basis | Turns | Doc Recall | Primary Label | Concrete Trace Evidence |
| --- | --- | ---: | ---: | --- | --- |
| `task_004` | `ACTION` | 12 | `0.0%` | `guessed_arg_or_skipped_read` | Made `0` `KB_search` calls and guessed `reason="customer_requests_human_no_specific_reason"` instead of `"account_ownership_dispute"`. |
| `task_005` | `DB` | 11 | `0.0%` | `retrieval_miss` | Made `0` `KB_search` calls, missed `doc_customer_support_special_support_codes_001` (`9K2X7M4P1N8Q3R5T6A` bypass), and changed email improperly (Oracle passed). |
| `task_017` | `DB` | 20 | `50.0%` | `search_loop_max_turns` | Ran `11` `KB_search` calls (2 duplicate consecutive queries on turns 10–12) and hit `max_turns=20` before giving `submit_cash_back_dispute_0589` (Oracle passed). |
| `task_029` | `DB` | 20 | `30.0%` | `policy_misread` | Called `transfer_to_human_agents` (`specialized_department_required`) on turn 13 instead of giving `submit_cash_back_dispute_0589`, then hit `max_turns=20`. |
| `task_037` | `DB` | 18 | `75.0%` | `tool_protocol_error` | Called `call_discoverable_agent_tool("get_user_dispute_history_7291")` without unlocking first, skipped `log_verification`, and never gave `get_card_last_4_digits`. |
| `task_044` | `DB` | 18 | `33.3%` | `guessed_arg_or_skipped_read` | Skipped `get_current_time()` (guessed `"2025-11-14 12:00:00 EST"`), skipped dispute/replacement checks, and prematurely closed Gold card on turn 16. |
| `task_045` | `DB` | 20 | `45.5%` | `guessed_arg_or_skipped_read` | Skipped `get_user_dispute_history_7291` & `get_pending_replacement_orders_5765`, queried unknown `pay_credit_card_balance`, and hit `max_turns=20` before statement credit. |
| `task_046` | `DB` | 20 | `33.3%` | `retrieval_miss` | Missed `pay_credit_card_from_checking_9182`, tried unlocking nonexistent `pay_credit_card_balance` / `check_credit_card_balance`, and looped until `max_turns=20`. |
| `task_049` | `MAX_STEPS` | 20 | `37.5%` | `tool_protocol_error` | Tried unlocking nonexistent `close_credit_card` (3×) & `make_payment`, guessed `"chk_h1i2j3k4l5"`, and hit `MAX_STEPS` at turn 20 across 4 cards. |
| `task_058` | `DB` | 20 | `20.0%` | `search_loop_max_turns` | Spent all `20` turns on `KB_search` (4 duplicate consecutive queries, `0` mutating calls) until user aborted with `###OUT-OF-SCOPE###`. |
| `task_065` | `DB` | 20 | `43.5%` | `search_loop_max_turns` | Ran `27` `KB_search` calls (turns 1–16), called `get_all_user_accounts_by_user_id_3847` directly once, and hit `max_turns=20` before account changes. |
| `task_073` | `DB` | 20 | `30.0%` | `search_loop_max_turns` | Ran `14` `KB_search` calls on Blue Account ATM fees (turns 6–19) without checking accounts/transactions or issuing credits before `max_turns=20`. |
| `task_075` | `DB` | 17 | `16.0%` | `retrieval_miss` | Missed `Green Fee-Free Account` vs `World Blue` comparison (`16%` recall) and opened `World Blue Account` instead of `Green Fee-Free Account`. |
| `task_087` | `DB` | 20 | `50.0%` | `policy_misread` | Unfroze Blue debit card but failed to unfreeze Green Fee-Free card or file Evergreen fraud dispute/reissue before hitting `max_turns=20`. |
| `task_088` | `MAX_STEPS` | 20 | `42.9%` | `tool_protocol_error` | Called `get_all_user_accounts_by_user_id_3847` before unlocking, guessed `log_verification` time (`10:30:00 EST`), and hit `MAX_STEPS` at turn 20. |
| `task_090` | `MAX_STEPS` | 20 | `50.0%` | `retrieval_miss` | Wasted turns 8–10 and 17–19 searching `KB_search` for nonexistent tool names (`get_bank_accounts_by_user_id`, etc.) and hit `MAX_STEPS` at turn 20. |
| `task_092` | `DB` | 20 | `50.0%` | `tool_protocol_error` | Made `6` direct discoverable calls without `unlock`/`call_discoverable_agent_tool`, skipped `get_current_time()`, and hit `max_turns=20`. |
| `task_096` | `DB` | 20 | `39.1%` | `search_loop_max_turns` | Ran `26` `KB_search` calls on Bronze/Gold Plus APYs without checking savings transactions or applying credits before `max_turns=20` (also guessed time). |
| `task_098` | `DB` | 11 | `26.3%` | `retrieval_miss` | Missed referral/checking docs, skipped `get_referrals_by_user` & `get_current_time()`, tried `open_webpage`, and recommended `Green Fee-Free` (Oracle passed). |

---

## 5. Data-Driven M2 Recommendations (Ranked Isolated Ablations)

Based strictly on the `B0` failure counts and `Oracle` cross-check (`13/20` max-turn hits, `10/20` direct discoverable calls in Oracle + `4/19` primary `tool_protocol_error` in B0, `33.62%` `bm25` recall + `5/19` `retrieval_miss` + `5/19` `search_loop_max_turns`):

1. **Ablation 1 — Discoverable-Tool Auto-Unlock / Protocol Guard + Mandatory Time/Read Preconditions (`tool_protocol_error`: 4 primary in B0, 10/20 direct-call tasks in Oracle; `guessed_arg_or_skipped_read`: 3 primary + 5 guessed timestamps):**
   - Intercept direct calls to discoverable tools or un-unlocked `call_discoverable_agent_tool` attempts inside `agent_core` / adapter boundary (or normalize/prompt-enforce `unlock_discoverable_agent_tool` -> `call_discoverable_agent_tool` and reject guessed `log_verification` timestamps until `get_current_time()` has been observed).
   - **Why #1:** Even with 100% golden documents inlined (`Oracle`), `qwen/qwen3.7-flash` still failed `16/20` tasks—dominated by direct/un-unlocked discoverable tool calls (`10/20` + `3/20`) and skipped prerequisite calls. Fixing tool execution mechanics unlocks ceiling headroom across *both* `bm25` and stronger retrieval.
2. **Ablation 2 — Search-Loop Breaker & Turn-Budget Guard (`search_loop_max_turns`: 5 primary, `13/20` `max_turns=20` hits in B0):**
   - Block duplicate/near-duplicate `KB_search` queries (and cap consecutive search-only turns without progress), returning a structured hint to act on retrieved documents or broaden/pivot queries.
   - **Why #2:** `5/19` B0 failures (`task_017`, `task_058`, `task_065`, `task_073`, `task_096`) burned 11–27 `KB_search` calls and hit `max_turns=20` without finishing execution—driving B0 token consumption (`8.48M` vs. `4.06M` in Oracle).
3. **Ablation 3 — Hybrid / Query-Expanded Retrieval + Core Policy Grounding (`retrieval_miss`: 5 primary, `3/20` pure retrieval gap in Oracle matrix, `33.62%` `bm25` recall):**
   - Improve policy discovery (e.g., query reformulation / hybrid or `bm25_grep` / higher `top_k` / structured index of discoverable tool names and general policy docs such as `special_support_codes_001` and `transfer_to_human_agents` tiers) so the agent finds the exact tool names and rules in 1–2 searches instead of guessing tool names (`task_046`, `task_049`, `task_090`) or skipping search (`task_004`, `task_005`).
