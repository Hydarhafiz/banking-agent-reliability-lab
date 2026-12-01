# Milestone 2.5 Turn-Budget Calibration & Candidate B5 Refinement Report (`dev` Split — 20 Tasks)

## Executive Summary
- **Fixed Control Variables:** Both M2.5 runs (`B0_40` and `B5`) used `openrouter/qwen/qwen3.7-flash` (`temperature=0.0`), `openrouter/openai/gpt-4.1-mini` (`temperature=0.0`, `validate_communication=False`), `retrieval_config="bm25"`, `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, and `orchestrator_max_steps=200` with zero banking-specific document IDs or preconditions in `src/agent_core/`.
- **Turn-Budget Calibration (`B0 (20t)` → `B0_40 (40t)`):** Raising `max_turns` from `20` to `40` while separating `orchestrator_max_steps=200` eliminated `MAX_STEPS` truncations (`0/20`) and cut `max_turns` hits by **92.3%** (`13/20 → 1/20`), raising macro required-doc recall `+5.71 pp` (`33.62% → 39.33%`). However, `pass^1` remained **`1 / 20` (`5.0%`)**, while unguarded token volume surged `+77.3%` (`8.48M → 15.04M`) and actual cost rose to `$0.520926`.
- **Refined Candidate `B5 (40t)` (`bm25` + `B1` Python-only guards + refined `B2` search breaker, `tool_protocol_grounding=False`):**
  - Matched `B0_40`'s `1 / 20` (`5.0%`) `pass^1` with **`0` Pass→Fail regressions** (`task_034` stayed Passing — confirming removing `tool_protocol_grounding` avoided the `B1` regression).
  - **Eliminated `100%` of direct & un-unlocked discoverable tool errors (`4/2 → 0/0`)** with **`10 / 10` (`100%`)** recovery on `B1` Python-only guards and **`0` false blocks** across all `36` triggers (`32 / 36` recovered overall).
  - **Eliminated `task_073` cap-retry burn:** Refined `consecutive_search_cap` (active-schema non-search tool hint + `search_cap_backoff_blocks=2` soft backoff) cut `task_073`'s `consecutive_search_cap` triggers from `10` consecutive blocks (`9` burned turns in `B4`) down to `3` triggers (`turns 9, 10, 12`, allowing `1` fresh search on `turn 11` before pivoting to account/transaction tools).
  - **Cut tokens and cost below `B0_40`:** `13.25M` tokens (`-11.9%` vs. `B0_40`), **`$0.431932`** actual billed USD (`-17.1%` vs. `B0_40`, and cheaper than `B0 (20t)`'s `$0.448542`), and highest macro doc recall (`40.95%`).
- **Total M2.5 Actual OpenRouter Spend:** **`$0.952858`** USD (`$0.520926` for `B0_40` + `$0.431932` for `B5`; `$1.315103` uncached list-price upper bound; `83.26%–84.50%` cache hit rate). *(Note: `B5` `task_029` initially hit an upstream OpenRouter `429` rate limit on turn 2 and was retried cleanly via `--resume-dir`.)*

---

## 1. Side-by-Side Comparison (`B0 (20t)` vs. `B0_40 (40t)` vs. `B5 (40t)`)

| Metric | `B0 (20t): Baseline` (`bm25`) | `B0_40 (40t): Baseline` (`bm25`) | `B5 (40t): Refined` (`bm25`) |
| --- | ---: | ---: | ---: |
| **Run ID** | `m1_dev_b0_bm25` | `m25_dev_b0_40turns` | `m25_dev_b5_refined` |
| **Max Turns / Orchestrator Max Steps** | `20` / `60` | `40` / `200` | `40` / `200` |
| **`pass^1` (Raw / %)** | `1 / 20` (`5.0%`) | `1 / 20` (`5.0%`) | `1 / 20` (`5.0%`) |
| **Doc Recall (Macro / Micro)** | `33.62%` / `36.45%` | `39.33%` / **`40.89%`** | **`40.95%`** / `38.42%` |
| **Tasks Hitting `max_turns`** | `13 / 20` | **`1 / 20`** | **`1 / 20`** |
| **Direct / Un-unlocked Tool Tasks** | `2` / `2` | `4` / `2` | **`0` / `0`** |
| **Guard Triggers (Total / Recovered / False Blocks)** | `0 / 0 / 0` | `0 / 0 / 0` | `36 / 32 / 0` |
| **Premature Stops (0 Mutating Calls)** | `1 / 20` | `1 / 20` | **`0 / 20`** |
| **p50 / p95 Latency (s)** | **`108.95s`** / **`142.28s`** | `120.51s` / `250.08s` | `132.48s` / `274.62s` |
| **Mean Latency (s)** | **`100.66s`** | `148.96s` | `140.79s` |
| **Total Tokens** | **`8,484,813`** | `15,043,349` | `13,252,768` (`-11.9%` vs. `B0_40`) |
| **Prompt Cache Hit Rate %** | `N/A` (pre-M2 logging) | **`84.50%`** | `83.26%` |
| **Actual Billed Cost (USD)** | `$0.448542`* | `$0.520926` | **`$0.431932`** (`-17.1%` vs. `B0_40`) |
| **Uncached Estimate (USD)** | `$0.448542`* | `$0.694308` | **`$0.620795`** |

*\*Note: `B0 (20t)` ran in M1 before cached-token / OpenRouter `user_usd` `raw_data` accounting was added; its user cost used the uncached list-price fallback.*

### `B5` Guardrail Trigger & Recovery Breakdown (`36` Total, `32/36` Recovered, `0` False Blocks)
- **`direct_unknown_tool` (`2` triggers, `2 / 2` recovered, `0` false blocks):** Intercepted `get_all_user_accounts_by_user_id_3847` called directly on `task_088` (turn 6) and `task_090` (turn 8); both unlocked and executed cleanly on the next turn (vs. `4` tasks / `19` direct discoverable calls in `B0_40`).
- **`un_unlocked_discoverable_tool` (`8` triggers, `8 / 8` recovered, `0` false blocks):** Intercepted un-unlocked `call_discoverable_agent_tool` attempts across `task_044`, `task_045`, `task_049`, `task_058`, `task_073`, `task_087` (`2×`), and `task_092`; all `8` unlocked cleanly on the next turn (vs. `2` un-unlocked tasks in `B0_40`).
- **`duplicate_search` (`7` triggers, `6 / 7` recovered, `0` false blocks):** Blocked genuine normalized duplicate `KB_search` queries on `task_044` (`1`), `task_058` (`1`), and `task_096` (`5`).
- **`consecutive_search_cap` (`19` triggers, `16 / 19` recovered, `0` false blocks):** Fired on `task_029` (`3`), `task_045` (`1`), `task_058` (`5`, including `3` in one parallel turn-5 batch), `task_065` (`1`), `task_073` (`3`), `task_087` (`2`), and `task_096` (`4`).
  - **`task_073` Verification:** In `B4`, `consecutive_search_cap` blocked `10` turns in a row (`turns 9–18`). In `B5`, `consecutive_search_cap` blocked turns `9` and `10` (listing all active non-search tools), allowed `1` fresh search on turn `11` via `search_cap_backoff_blocks=2`, re-armed on turn `12`, and pivoted cleanly to `unlock_discoverable_agent_tool` / `get_bank_account_transactions_9173` / `apply_checking_account_credit_5829`.

---

## 2. Per-Task Comparison & Flip Analysis (`B0_40` vs. `B5`)

Zero `Pass→Fail` or `Fail→Pass` outcome flips occurred between `B0_40` (`1/20`) and `B5` (`1/20`), though `B5` eliminated all discoverable-tool protocol failures and materially reduced missing-action counts on multi-step tasks (`task_058`, `task_065`, `task_087`, `task_090`):

| Task ID | `B0 (20t)` | `B0_40 (40t)` (Turns / Recall) | `B5 (40t)` (Turns / Recall) | Triggers (`B5`) | Key Behavioral Difference & Failure Root Cause |
| --- | :---: | :---: | :---: | ---: | --- |
| `task_004` | Fail (`12t`) | Fail (`5t` / `0.0%`) | Fail (`10t` / `0.0%`) | `0` | Both skipped `KB_search` (`0%` recall): `B0_40` changed email without verification; `B5` transferred with `customer_requests_human_no_specific_reason` instead of `account_ownership_dispute`. |
| `task_005` | Fail (`11t`) | Fail (`7t` / `0.0%`) | Fail (`9t` / `0.0%`) | `0` | Both made `0` `KB_search` calls (missed special support bypass code) and guessed `log_verification` time. |
| `task_017` | Fail (`20t`) | Fail (`22t` / `75.0%`) | Fail (`19t` / `75.0%`) | `0` | Both avoided `max_turns` (`75%` recall), but `B0_40` missed `give_discoverable_user_tool` (`submit_cash_back_dispute_0589`) and `B5` guessed `log_verification` time. |
| `task_029` | Fail (`20t`) | Fail (`19t` / `20.0%`) | Fail (`21t` / `20.0%`) | `3` | Both guessed `log_verification` time and failed cash-back dispute (`B5` recovered all cap triggers via backoff and transferred). |
| `task_034` | **Pass** (`11t`) | **Pass** (`9t` / `0.0%`) | **Pass** (`11t` / `100.0%`) | `0` | **Stayed Passing in both `B0_40` and `B5`:** Removing `tool_protocol_grounding` completely prevented the `B1` over-verification regression. |
| `task_037` | Fail (`18t`) | Fail (`19t` / `50.0%`) | Fail (`21t` / `50.0%`) | `0` | `B0_40` guessed `log_verification` time + missed user tool; `B5` called `get_current_time()` correctly but still missed `give_discoverable_user_tool`. |
| `task_044` | Fail (`18t`) | Fail (`31t` / `33.3%`) | Fail (`29t` / `33.3%`) | `2` | `B0_40` had `4` duplicate consecutive searches and guessed time; `B5` caught un-unlocked `log_credit_card_closure_reason_4521` and duplicate search cleanly. |
| `task_045` | Fail (`20t`) | Fail (`18t` / `27.3%`) | Fail (`28t` / `45.5%`) | `2` | `B0_40` stopped with `0` mutating calls; `B5` recovered un-unlocked `get_all_user_accounts_by_user_id_3847`, raised recall `+18.2 pp`, and executed `8/15` more expected steps (still guessed time). |
| `task_046` | Fail (`20t`) | Fail (`22t` / `66.7%`) | Fail (`15t` / `33.3%`) | `0` | Both guessed `log_verification` time and missed `pay_credit_card_from_checking_9182`. |
| `task_049` | Fail (`20t`) | Fail (`26t` / `50.0%`) | Fail (`30t` / `37.5%`) | `1` | `B0_40` had `1` direct unknown call; `B5` caught un-unlocked `get_closure_reason_history_8293` cleanly (both missed multi-card closure preconditions). |
| `task_058` | Fail (`20t`) | Fail (`30t` / `40.0%`) | Fail (`27t` / `40.0%`) | `7` | `B5` executed `open_bank_account_4821` accurately (`0` missing actions except `log_verification` due to guessed `time_verified='2025-06-18 14:30:00 EST'`). |
| `task_065` | Fail (`20t`) | Fail (`27t` / `39.1%`) | Fail (`26t` / `34.8%`) | `1` | `B5` passed `log_verification` and cut missing actions `4 → 2` (still missed full multi-account optimization). |
| `task_073` | Fail (`20t`) | Fail (`32t` / `80.0%`) | Fail (`31t` / `40.0%`) | `4` | **No cap-retry burn in `B5`:** `3` cap triggers (`turns 9, 10, 12`) + `1` backoff search (`turn 11`) pivoted cleanly to account/credit tools (`B0_40` had an un-unlocked error; `B5` caught it cleanly; failed on guessed time + credit amount). |
| `task_075` | Fail (`17t`) | Fail (`14t` / `16.0%`) | Fail (`11t` / `8.0%`) | `0` | Pure retrieval miss (`8%–16%` recall) led to opening wrong checking tier (`Light Green` / `World Blue`). |
| `task_087` | Fail (`20t`) | Fail (`24t` / `60.0%`) | Fail (`40t` / `80.0%`) | `4` | `B0_40` failed `9` actions with un-unlocked error; `B5` hit `max_turns=40` after `80%` recall and `2` clean un-unlocked recoveries, leaving only `3` missed actions. |
| `task_088` | Fail (`20t`) | Fail (`36t` / `57.1%`) | Fail (`19t` / `50.0%`) | `1` | `B0_40` made `6` direct discoverable calls; `B5` intercepted turn-6 direct call (`1/1` recovered), cutting turns `36 → 19`. |
| `task_090` | Fail (`20t`) | Fail (`17t` / `41.7%`) | Fail (`36t` / `50.0%`) | `1` | `B0_40` made `7` direct calls and failed `16` expected actions; `B5` intercepted turn-8 direct call (`1/1` recovered) and completed `15/16` expected actions (missed `1` call). |
| `task_092` | Fail (`20t`) | Fail (`33t` / `50.0%`) | Fail (`24t` / `50.0%`) | `1` | `B0_40` made `5` direct calls; `B5` caught un-unlocked call cleanly (both missed `log_verification` time + multi-card steps). |
| `task_096` | Fail (`20t`) | Fail (`40t` / `43.5%`) | Fail (`37t` / `34.8%`) | `9` | `B0_40` burned `30` `KB_search` calls (`2` consecutive dupes) and hit `max_turns=40`; `B5` broke search loops (`9` triggers), queried both savings accounts by turn 19, then transferred (`complex_billing_dispute`). |
| `task_098` | Fail (`11t`) | Fail (`14t` / `36.8%`) | Fail (`15t` / `36.8%`) | `0` | Both missed `get_referrals_by_user` + `submit_referral` (`B5` also guessed `log_verification` time). |

---

## 3. Why `pass^1` Stayed `1/20` at `40` Turns & M3 Freeze Recommendation

### Root Causes Exposed After Removing the `20`-Turn Bottleneck
1. **Guessed `log_verification` Timestamps (`8/20` tasks in `B0_40`, `11/20` in `B5`):** Even with `40` turns and clean discoverable-tool unlocking, `qwen/qwen3.7-flash` routinely fabricated `time_verified` (e.g., `15:30:00 EST` or `14:30:00 EST` instead of calling `get_current_time()` first, which returned `03:40:00 EST`). On `task_058`, this single error was the **only** failed action check in `B5`.
2. **BM25 Retrieval Ceiling (`39.3%–41.0%` macro recall):** Tasks requiring specific policy parameters or unintuitive doc titles (`task_004`, `task_005`, `task_075`, `task_098`) still failed at `0%–37%` recall regardless of turn budget.

### M3 Freeze Recommendation (`B0_40` vs. `B5` on `held_out` × 4 Trials)
- **Recommendation: Freeze `B5` (`configs/m25_dev_b5_refined.json`: `bm25`, `max_turns=40`, `orchestrator_max_steps=200`, `B1` Python-only guards ON, `tool_protocol_grounding` OFF, refined `B2` search breaker ON) over `B0_40` for M3.**
- **Evidence Backing `B5` over `B0_40`:**
  1. **Zero regressions:** Identical `pass^1` (`1/20`, `5.0%`), `task_034` stays Passing, and `0` false blocks across `36` triggers.
  2. **100% elimination of discoverable-tool protocol errors:** `4/2` direct/un-unlocked error tasks in `B0_40` → **`0/0`** in `B5` (`10/10` recovered).
  3. **Lower cost, fewer tokens, higher recall:** `B5` cuts total tokens by **`11.9%`** (`13.25M` vs. `15.04M`), cuts actual OpenRouter spend by **`17.1%`** (`$0.431932` vs. `$0.520926`), reduces mean task latency (`140.79s` vs. `148.96s`), eliminates premature zero-mutating stops (`0` vs. `1`), and improves macro doc recall (`40.95%` vs. `39.33%`).
  4. **Projected `held_out` × 4 Trials Budget (`30` tasks × `4` = `120` simulations = `6×` dev):** `B5` projects to **`~$2.59`** USD actual billed cost (vs. `~$3.13` for `B0_40`), fitting comfortably within the `$20.00` project ceiling. *(If M3 runs a paired baseline arm alongside `B5` for statistical `pass^k` comparison on `held_out`, keep `B0_40` as the unguarded control arm; total paired M3 spend projects to `~$5.72` USD.)*
