# Milestone 2.6: `Claude Haiku 5.5` Model Upgrade & Ungrounded-Timestamp Guard Report (`dev` Split — 20 Tasks)

## Executive Summary
- **Fixed Control Variables:** Both M2.6 dev runs (`H0` and `H1`) used `openrouter/anthropic/claude-haiku-5.5` (`agent_temperature=None`, `agent_llm_args={"reasoning_effort": "low"}`, OpenRouter Anthropic `cache_control={"type": "ephemeral"}`), `openrouter/openai/gpt-4.1-mini` (`temperature=0.0`, `validate_communication=False`), `retrieval_config="bm25"`, `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, and `orchestrator_max_steps=200` with zero banking-specific document IDs or tool names in `src/agent_core/`.
- **2-Task Precheck & Caching Fix (`task_034`, `task_058`):**
  - Initial `medium`-effort precheck hit zero `400` parameter/thinking-block errors, passed `task_034` (`$0.007527`), and exposed two critical issues on `task_058` (`$0.607767` > `$0.15/task`): (1) `agent_cached_tokens=0` because Anthropic Claude on OpenRouter requires explicit `cache_control: {"type": "ephemeral"}` (`1.47%` combined cache hit rate), and (2) Haiku passed `"time_verified": "PLACEHOLDER"` before calling `get_current_time` and crossed `100,000` prompt tokens (`116,784` max) for `10` turns.
  - Enabling OpenRouter Anthropic `cache_control` in `LiteLLMClient`, adding literal-placeholder protection to `ungrounded_timestamp_guard`, and switching to `reasoning_effort="low"` cut `task_058` cost by **84.1%** (`$0.607767 → $0.096891`), raised combined cache hit rate to **`90.88%`**, and kept both tasks under `$0.10/task` (`$0.110189` total, `$0.055/task` avg).
- **`H0 (Haiku Baseline)` vs. `H1 (Haiku B5+)` on `20` `dev` Tasks:**
  - **Model upgrade impact (`Qwen B0_40/B5` → `Haiku H0/H1`):** `Claude Haiku 5.5` lifted `pass^1` from `1/20` (`5.0%`) to **`3/20` (`15.0%`)** in `H0` and **`2/20` (`10.0%`)** in `H1`, cut p50 latency nearly in half (`120.5s–132.5s → 62.4s–65.1s`), eliminated `max_turns` cutoffs (`1/20 → 0/20`), and boosted macro doc recall (`39.33%–40.95% → 48.68%–54.99%`).
  - **Guardrail impact (`H0` → `H1`):** `H1` eliminated `100%` of direct & un-unlocked discoverable-tool errors (`1/1 → 0/0`), eliminated premature zero-mutating stops (`1/20 → 0/20`), achieved **`22 / 22` (`100%`)** guardrail recoveries with **`0` false blocks** (including **`5 / 5`** recoveries on `ungrounded_timestamp_guard`), eliminated all guessed-timestamp `log_verification` failures on verified customers (`5` tasks in `H0` → `0` in `H1`), raised cache hit rate to **`92.08%`**, and lowered billed USD spend by **`7.7%`** (`$0.565327 → $0.521636`).
  - **Why `H0` (`3/20`) edged `H1` (`2/20`) on `pass^1`:** The single flip (`task_017` `Pass → Fail`) was caused by stochastic `KB_search` query selection (`H1` stopped searching after `2` queries vs. `6` in `H0` and offered a transfer before discovering `submit_cash_back_dispute_0589`)—zero search-cap or tool-protocol guards fired on `task_017`, and `ungrounded_timestamp_guard` actually *fixed* `task_017`'s `log_verification` call (`"PLACEHOLDER"` → `2025-11-14 03:40:00 EST`).
- **Total M2.6 Actual OpenRouter Spend:** **`$1.812446`** USD across all 4 live runs (`$0.615294` initial `medium` precheck + `$0.110189` calibrated `low` precheck + `$0.565327` `H0` + `$0.521636` `H1`; uncached list-price upper bound `$3.558876`).

---

## 1. Precheck Summary (`task_034`, `task_058`)

| Precheck Run | `reasoning_effort` | OpenRouter `cache_control` | `task_034` Outcome / Latency / Cost | `task_058` Outcome / Latency / Cost | Combined Cache Hit Rate | Total Cost (USD) |
| --- | :---: | :---: | :---: | :---: | ---: | ---: |
| `m26_haiku_precheck` | `medium` | Off | Pass / `25.43s` / `$0.007527` | Fail / `101.39s` / `$0.607767` (`10` turns `≥100k`) | `1.47%` (`0` agent cached) | `$0.615294` |
| `m26_haiku_precheck_low` | `low` | On (`ephemeral`) | Pass / `60.05s` / `$0.013298` | Fail / `99.24s` / `$0.096891` (`9` turns `≥100k`) | **`90.88%`** (`1,415,523` cached) | **`$0.110189`** (`$0.055/task`) |

- **Checkpoint Decision:** Because `medium` without caching exceeded `$0.15/task` (`$0.607767` on `task_058`), we added OpenRouter Anthropic `cache_control` and calibrated `reasoning_effort="low"` on the same 2 tasks. Both tasks passed the `< $0.10/task` threshold (`$0.013298` and `$0.096891`) with zero `400` errors and `90.88%` prompt cache reuse, so `reasoning_effort="low"` was pinned identically for `H0` and `H1`.

---

## 2. Side-by-Side Comparison (`B0_40` vs. `B5` vs. `H0` vs. `H1`)

| Metric | `B0_40 (Qwen)` | `B5 (Qwen)` | `H0 (Haiku Baseline)` | `H1 (Haiku B5+)` |
| --- | ---: | ---: | ---: | ---: |
| **Run ID** | `m25_dev_b0_40turns` | `m25_dev_b5_refined` | `m26_dev_h0_haiku_baseline` | `m26_dev_h1_haiku_b5plus` |
| **Agent LLM** | `qwen3.7-flash` | `qwen3.7-flash` | `claude-haiku-5.5` (`low`) | `claude-haiku-5.5` (`low`) |
| **`pass^1` (Raw / %)** | `1 / 20` (`5.0%`) | `1 / 20` (`5.0%`) | **`3 / 20` (`15.0%`)** | `2 / 20` (`10.0%`) |
| **Doc Recall (Macro / Micro)** | `39.33%` / `40.89%` | `40.95%` / `38.42%` | **`54.99%` / `48.77%`** | `48.68%` / `46.31%` |
| **Tasks Hitting `max_turns` (`40`)** | `1 / 20` | `1 / 20` | **`0 / 20`** | **`0 / 20`** |
| **Direct / Un-unlocked Tool Tasks** | `4` / `2` | **`0` / `0`** | `1` / `1` | **`0` / `0`** |
| **Premature Stops (0 Mutating Calls)** | `1 / 20` | **`0 / 20`** | `1 / 20` | **`0 / 20`** |
| **Guard Triggers (Total / Recovered / False Blocks)** | `0 / 0 / 0` | `36 / 32 / 0` | `0 / 0 / 0` | **`22 / 22 / 0`** |
| **p50 / p95 Latency (s)** | `120.51s` / `250.08s` | `132.48s` / `274.62s` | `65.06s` / **`125.48s`** | **`62.37s`** / `152.30s` |
| **Mean Latency (s)** | `148.96s` | `140.79s` | **`68.26s`** | `75.88s` |
| **Total Tokens** | `15,043,349` | `13,252,768` | **`13,234,283`** | `14,358,013` |
| **Prompt Cache Hit Rate %** | `84.50%` | `83.26%` | `90.84%` | **`92.08%`** |
| **Actual Billed Cost (USD)** | `$0.520926` | **`$0.431932`** | `$0.565327` | `$0.521636` (`-7.7%` vs. `H0`) |
| **Uncached Estimate (USD)** | `$0.694308` | `$0.620795` | `$1.544270` | `$1.654119` |
| **Long-Context (`≥100k` Turn) Warnings** | `N/A` | `N/A` | `2` tasks (`18` turns) | `2` tasks (`11` turns) |

### `H1` Guardrail Trigger & Recovery Breakdown (`22 / 22` Recovered, `0` False Blocks)
- **`direct_unknown_tool` (`9` triggers, `9 / 9` recovered, `0` false blocks):** Caught direct discoverable tool calls on `task_044` (`1`), `task_049` (`1`), `task_090` (`3` in turn 10), and `task_092` (`4` in turn 11); all unlocked cleanly via `unlock_discoverable_agent_tool` on the next turn.
- **`un_unlocked_discoverable_tool` (`3` triggers, `3 / 3` recovered, `0` false blocks):** Intercepted un-unlocked `call_discoverable_agent_tool` calls on `task_044` (`1`), `task_065` (`1`), and `task_090` (`1`).
- **`consecutive_search_cap` (`5` triggers, `5 / 5` recovered, `0` false blocks):** Fired on `task_058` (`3` in turn 5) and `task_073` (`2` in turn 15) after `4` consecutive search-only turns; both immediately pivoted to verification/account tools.
- **`ungrounded_timestamp` (`5` triggers, `5 / 5` recovered, `0` false blocks):** Blocked ungrounded timestamps/placeholders passed to `log_verification` before calling `get_current_time` on `task_017` (`"PLACEHOLDER"`), `task_046` (`"2025-01-01 00:00:00"`), `task_058` (`"2025-01-01 00:00:00"`), `task_092` (`"2025-01-01 00:00:00 UTC"`), and `task_098` (`"2025-01-01 00:00:00"`). All `5` immediately called `get_current_time()` and logged the exact `2025-11-14 03:40:00 EST` timestamp.

---

## 3. Per-Task Comparison & Failure Summary (`H0` vs. `H1`)

| Task ID | `H0` (Turns / Recall) | `H1` (Turns / Recall) | Flip | `H1` Triggers | Missed Actions (`H0` → `H1`) & Failure Root Cause |
| --- | :---: | :---: | :---: | ---: | --- |
| `task_004` | **Pass** (`9t` / `100.0%`) | **Pass** (`8t` / `100.0%`) | — | `0` | Both passed (`ACTION`: verified ownership-dispute transfer). |
| `task_005` | Fail (`12t` / `100.0%`) | Fail (`11t` / `0.0%`) | — | `0` | `2 → 2`: Both missed the special support bypass verification code (`9K2X7M4P1N8Q3R5T6A`). |
| `task_017` | **Pass** (`19t` / `75.0%`) | Fail (`13t` / `50.0%`) | **Pass→Fail** | `1` | `ungrounded_timestamp` fixed `log_verification`, but `H1` stopped after `2` searches (vs. `6` in `H0`) and transferred without giving `submit_cash_back_dispute_0589`. |
| `task_029` | Fail (`15t` / `30.0%`) | Fail (`12t` / `30.0%`) | — | `0` | `7 → 7`: Both failed to discover `submit_cash_back_dispute_0589` user tool under `bm25`. |
| `task_034` | **Pass** (`13t` / `50.0%`) | **Pass** (`11t` / `0.0%`) | — | `0` | Both passed (`ACTION`: prompt human transfer after repeated customer requests). |
| `task_037` | Fail (`17t` / `75.0%`) | Fail (`12t` / `75.0%`) | — | `0` | `4 → 4`: Both missed `submit_cash_back_dispute_0589` and `apply_credit_card_statement_credit_*`. |
| `task_044` | Fail (`15t` / `33.3%`) | Fail (`24t` / `33.3%`) | — | `2` | `7 → 5`: `H1` fixed `log_verification` (which `H0` guessed as `2025-01-01`) and recovered 2 discoverable-tool errors; still missed multi-card closure policy steps. |
| `task_045` | Fail (`26t` / `63.6%`) | Fail (`13t` / `27.3%`) | — | `0` | `9 → 14`: `H0` guessed `"pending"` for `time_verified`; `H1` retrieved fewer docs and stopped earlier. |
| `task_046` | Fail (`8t` / `33.3%`) | Fail (`17t` / `66.7%`) | — | `1` | `2 → 2`: `H1` fixed `time_verified` via guard and doubled recall; both missed `pay_credit_card_from_checking_9182`. |
| `task_049` | Fail (`27t` / `37.5%`) | Fail (`29t` / `37.5%`) | — | `1` | `10 → 10`: `H1` caught direct `get_closure_reason_history_8293`; both missed closure eligibility preconditions. |
| `task_058` | Fail (`15t` / `20.0%`) | Fail (`18t` / `60.0%`) | — | `4` | `3 → 3`: `H0` had `0` mutating calls (`log_verification` missed); `H1` recovered `time_verified` + opened `Silver Account`, only missing card/account selection alignment. |
| `task_065` | Fail (`20t` / `47.8%`) | Fail (`23t` / `26.1%`) | — | `1` | `2 → 3`: `H1` caught un-unlocked debit-card lookup; both missed full multi-account optimization actions. |
| `task_073` | Fail (`17t` / `50.0%`) | Fail (`23t` / `80.0%`) | — | `2` | `11 → 1`: `H0` guessed `"2025-11-14"` and skipped all credits; `H1` passed `log_verification`, hit `80%` recall, and missed only `1` credit call. |
| `task_075` | Fail (`11t` / `32.0%`) | Fail (`14t` / `36.0%`) | — | `0` | `2 → 2`: BM25 retrieval miss (`32%–36%` recall) prevented finding the target checking account tier/tool. |
| `task_087` | Fail (`21t` / `70.0%`) | Fail (`38t` / `80.0%`) | — | `0` | `10 → 2`: `H1` cut missed actions from `10` to `2` (`80%` recall) before user stopped; logged `"PENDING_TIMESTAMP"` then corrected via `get_current_time`. |
| `task_088` | Fail (`14t` / `50.0%`) | Fail (`17t` / `57.1%`) | — | `0` | `10 → 10`: Both missed discoverable account/card lookup & adjustment workflow (`50%–57%` recall). |
| `task_090` | Fail (`28t` / `66.7%`) | Fail (`27t` / `75.0%`) | — | `4` | `1 → 1`: `H0` missed `log_verification` (`"pending"`); `H1` fixed `log_verification` + recovered `4` discoverable-tool errors, missing `1` transaction/credit step. |
| `task_092` | Fail (`30t` / `83.3%`) | Fail (`39t` / `58.3%`) | — | `5` | `3 → 2`: `H1` recovered `time_verified` + `4` direct unknown calls, missing only `close_debit_card_4721` + transfer. |
| `task_096` | Fail (`16t` / `34.8%`) | Fail (`15t` / `39.1%`) | — | `0` | `9 → 6`: `H1` improved recall and unlocked `get_bank_account_transactions_9173`; both missed interest discrepancy credits. |
| `task_098` | Fail (`9t` / `47.4%`) | Fail (`9t` / `42.1%`) | — | `1` | `1 → 1`: `H1` caught `"2025-01-01 00:00:00"`; both recommended wrong checking account tier for referral (`Blue Account` missed). |

### Remaining `H1` Failure Themes
1. **BM25 Retrieval & User-Tool Discovery Ceiling (`48.68%` macro recall):** Tasks requiring specific tier rules or discoverable user tools (`task_005`, `task_017`, `task_029`, `task_037`, `task_075`, `task_096`, `task_098`) still fail when `KB_search` (`bm25`) misses key policy documents or the agent stops searching early.
2. **Multi-Step Completeness & Non-Timestamp Phrases (`task_073`, `task_087`, `task_090`, `task_092`):** `H1` cut missed actions sharply on `task_073` (`11 → 1`) and `task_087` (`10 → 2`), and eliminated all `5` `H0` `log_verification` misses (`task_044`, `task_045`, `task_058`, `task_073`, `task_090`), though `2` tasks (`task_087`, `task_096`) emitted non-timestamp strings (`"PENDING_TIMESTAMP"`, `"2025-11-14 (verification time pending get_current_time)"`) before calling `get_current_time` on their own.

---

## 4. M3 Freeze Recommendation (`H0` vs. `H1` on `held_out` × 4 Trials)
- **Recommendation: Freeze `H1` (`configs/m26_dev_h1_haiku_b5plus.json`) as the guarded candidate for M3 (`held_out` × `4` trials), optionally paired with `H0` (`configs/m26_dev_h0_haiku_baseline.json`) as the unguarded Haiku control arm.**
- **Why `H1` over `H0`:**
  1. **Zero guardrail-caused regressions:** `H1`'s `22 / 22` triggers achieved **`100%` recovery with `0` false blocks**. The `task_017` flip was unrelated `KB_search` variance where `ungrounded_timestamp` actually helped fix `log_verification`.
  2. **Clean tool & timestamp protocol:** `H1` eliminated `100%` of direct/un-unlocked tool errors (`1/1 → 0/0`), eliminated premature zero-mutating stops (`1/20 → 0/20`), and cut `log_verification` failures from `5` tasks in `H0` down to `0` missed `log_verification` actions (outside `task_005`'s bypass code).
  3. **Lower cost & faster median latency:** `H1` cost **`$0.521636`** (`-7.7%` vs. `H0`'s `$0.565327`) with **`92.08%`** prompt cache hit rate and **`62.37s`** p50 latency.
- **Projected M3 Budget (`30` `held_out` tasks × `4` trials = `120` simulations = `6×` dev):**
  - **`H1` only:** `~$3.13` USD actual billed (`~$9.92` uncached upper bound).
  - **Paired `H0` + `H1` (recommended for statistical `pass^k` comparison on `held_out`):** `~$3.39` (`H0`) + `~$3.13` (`H1`) = **`~$6.52`** USD actual billed, fitting comfortably inside the `$20.00` project ceiling (`$15.22` remaining after `$4.779928` cumulative M0–M2.6 actual spend).
