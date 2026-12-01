# Milestone 2.7: Single-Variable Reasoning Effort Check (`H1 low` vs. `H1 medium` on `dev`)

## Executive Summary
- **Single-Variable Control:** Using identical code (`zero` changes to `src/agent_core/`), identical guardrails (`B1` Python-only guards + backoff `B2` search breaker + `ungrounded_timestamp_guard`, `tool_protocol_grounding=false`), identical OpenRouter Anthropic `cache_control={"type": "ephemeral"}`, identical `user_llm` (`gpt-4.1-mini`, `temperature=0.0`), `retrieval_config="bm25"`, `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, and `orchestrator_max_steps=200`, we changed **only** `agent_llm_args.reasoning_effort` from `"low"` (`m26_dev_h1_haiku_b5plus`) to `"medium"` (`m27_dev_h1_haiku_medium`, `max_run_cost_usd="2.00"`).
- **Headline Outcome — `medium` Does Not Justify Its `2.08×` Cost:**
  - **`pass^1`:** `H1 (medium)` scored **`3 / 20` (`15.0%`)** vs. `H1 (low)`'s `2 / 20` (`10.0%`), merely matching unguarded `H0 (low)` (`3 / 20`, `15.0%`) by flipping `task_017` back to `Pass` via more `KB_search` queries (`6` vs. `2`).
  - **Near-Miss Tasks (`0 / 4` Closed):** None of `task_073`, `task_087`, `task_090`, or `task_092` flipped to `Pass`, and `3` of the `4` got worse or stayed flat on missed actions (`task_073`: `1 → 4`, `task_087`: `2 → 8`, `task_090`: `1 → 1`, `task_092`: `2 → 3`).
  - **Cost, Long-Context Tier & Latency Spike:** `H1 (medium)` **more than doubled** actual OpenRouter spend from **`$0.521636`** (`H1 low`) to **`$1.083536`** (**`+107.7%`**), raised total tokens **`+62.9%`** (`14.36M → 23.38M`), pushed `≥100k`-token long-context turns up **`4.8×`** (`11` turns across `2` tasks → **`53` turns across `5` tasks**), slowed p50 latency **`+39.9%`** (`62.37s → 87.24s`), and introduced `1` `max_turns=40` hit (`task_088` vs. `0 / 20` in both `low` runs).
- **M3 Freeze Decision:** **Freeze `reasoning_effort="low"` (`H1` paired with `H0` control) immediately and start M3 (`held_out` × `4` trials).** Do not run `H0 (medium)` and do not switch M3 to `medium`.
- **Total M2.7 Actual OpenRouter Spend:** **`$1.083536`** USD (`$2.628991` uncached list-price upper bound; cumulative M0–M2.7 actual spend is `$5.863464` of the `$20.00` project ceiling).

---

## 1. Side-by-Side Comparison (`H0 low` vs. `H1 low` vs. `H1 medium`)

| Metric | `H0 (low)` | `H1 (low)` | `H1 (medium)` | `H1 (medium)` vs. `H1 (low)` |
| --- | ---: | ---: | ---: | ---: |
| **Run ID** | `m26_dev_h0_haiku_baseline` | `m26_dev_h1_haiku_b5plus` | `m27_dev_h1_haiku_medium` | — |
| **Agent LLM (`reasoning_effort`)** | `claude-haiku-5.5` (`low`) | `claude-haiku-5.5` (`low`) | `claude-haiku-5.5` (`medium`) | `"low"` → `"medium"` |
| **`pass^1` (Raw / %)** | **`3 / 20` (`15.0%`)** | `2 / 20` (`10.0%`) | **`3 / 20` (`15.0%`)** | `+1` task (`+5.0%`, ties `H0`) |
| **Doc Recall (Macro / Micro)** | `54.99%` / `48.77%` | `48.68%` / `46.31%` | **`66.99%` / `60.59%`** | `+18.31` / `+14.28` pts |
| **Tasks Hitting `max_turns` (`40`)** | **`0 / 20`** | **`0 / 20`** | `1 / 20` (`task_088`) | `+1` |
| **Direct / Un-unlocked Tool Tasks** | `1` / `1` | **`0` / `0`** | **`0` / `0`** | `0` / `0` (clean) |
| **Guard Triggers (Total / Rec / False Blocks)** | `0 / 0 / 0` | `22 / 22 / 0` | `13 / 12 / 0` | `-9` triggers; `0` false blocks |
| **p50 / p95 Latency (s)** | `65.06s` / **`125.48s`** | **`62.37s`** / `152.30s` | `87.24s` / `168.37s` | **`+39.9%`** / `+10.6%` |
| **Mean Latency (s)** | **`68.26s`** | `75.88s` | `95.61s` | `+26.0%` |
| **Total Tokens** | **`13,234,283`** | `14,358,013` | `23,382,207` | **`+62.9%`** |
| **Prompt Cache Hit Rate %** | `90.84%` | `92.08%` | **`93.15%`** | `+1.07` pts |
| **`≥100k` Turn Warnings (Tasks / Turns)** | `2` tasks (`18` turns) | **`2` tasks (`11` turns)** | `5` tasks (`53` turns) | **`4.8×`** more 100k+ turns |
| **Actual Billed Cost (USD)** | `$0.565327` | **`$0.521636`** | `$1.083536` | **`+107.7%` (`2.08×`)** |
| **Uncached Estimate (USD)** | **`$1.544270`** | `$1.654119` | `$2.628991` | `+58.9%` |

### `H1 (medium)` Guardrail Summary (`13` Triggers, `12` Recovered, `0` False Blocks)
- **`consecutive_search_cap` (`6` triggers, `6 / 6` recovered, `0` false blocks):** `task_058` (`3` on turn 5) and `task_065` (`3` on turn 12); both pivoted to non-search tools on the next turn.
- **`direct_unknown_tool` (`2` triggers, `1 / 2` counted recovered, `0` false blocks):** Caught direct calls to `get_debit_cards_by_account_id_7823` (turn 6, unlocked turn 7) and `get_bank_account_transactions_9173` (turn 19) on `task_088`. On turn 20 of `task_088`, the model issued `call_discoverable_agent_tool` without unlocking first (`un_unlocked_discoverable_tool` intercepted it and recovered on the same turn), which caused turn 19's `direct_unknown_tool` entry to be tallied as `recovered=False` even though the tool was cleanly unlocked and executed on turns 20–21.
- **`un_unlocked_discoverable_tool` (`2` triggers, `2 / 2` recovered, `0` false blocks):** `task_046` (turn 10) and `task_088` (turn 20).
- **`ungrounded_timestamp` (`3` triggers, `3 / 3` recovered, `0` false blocks):** Caught `"2025-01-01 00:00:00"` (`task_088`, `task_098`) and `"PLACEHOLDER"` (`task_096`); all `3` called `get_current_time()` and logged `2025-11-14 03:40:00 EST`. (On `task_073` turn 3, `H1 (medium)` emitted `"2025-11-14 (verification time pending)"`, which contained a valid calendar date prefix and slipped past the ungrounded-timestamp check, failing `log_verification`.)

---

## 2. Per-Task Comparison (`H1 low` vs. `H1 medium`)

| Task ID | `H1 (low)` (Turns / Recall) | `H1 (medium)` (Turns / Recall) | Flip | Missed Actions (`low → medium`) | Cost (`low → medium`) & Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| `task_004` | **Pass** (`8t` / `100.0%`) | **Pass** (`7t` / `100.0%`) | — | `0/1 → 0/1` | `$0.0049 → $0.0052`: Both passed (`ACTION` transfer). |
| `task_005` | Fail (`11t` / `0.0%`) | Fail (`14t` / `100.0%`) | — | `2/3 → 2/3` | `$0.0046 → $0.0083`: Found doc (`100%` recall) but still missed bypass code workflow. |
| **`task_017`** *(near-miss)* | Fail (`13t` / `50.0%`) | **Pass** (`17t` / `75.0%`) | **Fail→Pass** | `DB: False → True` | `$0.0080 → $0.0164`: Searched `6` times (vs. `2`), found `submit_cash_back_dispute_0589`, gave user tool (`db_match=True`). |
| `task_029` | Fail (`12t` / `30.0%`) | Fail (`29t` / `60.0%`) | — | `7/8 → 7/8` | `$0.0079 → $0.0390`: Doubled recall (`30% → 60%`) but still failed cash-back dispute workflow. |
| `task_034` | **Pass** (`11t` / `0.0%`) | **Pass** (`12t` / `50.0%`) | — | `0/9 → 0/9` | `$0.0110 → $0.0162`: Both passed (`ACTION` human transfer). |
| `task_037` | Fail (`12t` / `75.0%`) | Fail (`18t` / `75.0%`) | — | `4/8 → 4/8` | `$0.0133 → $0.0252`: Same `4` missed actions (`submit_cash_back_dispute_0589` & credit). |
| `task_044` | Fail (`24t` / `33.3%`) | Fail (`14t` / `66.7%`) | — | `5/10 → 4/10` | `$0.0195 → $0.0152`: Higher recall (`66.7%`), still missed `get_user_dispute_history_7291` & closure log. |
| `task_045` | Fail (`13t` / `27.3%`) | Fail (`26t` / `63.6%`) | — | `14/15 → 6/15` | `$0.0145 → $0.0606` (`4` turns `≥100k`): Cut missed actions `14 → 6`, still missed pay/credit/history calls. |
| `task_046` | Fail (`17t` / `66.7%`) | Fail (`28t` / `66.7%`) | — | `2/3 → 2/3` | `$0.0166 → $0.0311`: Both missed `get_all_user_accounts_by_user_id_3847` / payment action. |
| `task_049` | Fail (`29t` / `37.5%`) | Fail (`25t` / `37.5%`) | — | `10/19 → 15/19` | `$0.0166 → $0.0235`: Regressed on closure eligibility & transfer (`10 → 15` missed). |
| `task_058` | Fail (`18t` / `60.0%`) | Fail (`20t` / `60.0%`) | — | `3/4 → 1/4` | `$0.0491 → $0.2040` (`16` turns `≥100k`): Cut misses `3 → 1`, still missed `open_bank_account_4821` args (`4.2×` cost). |
| `task_065` | Fail (`23t` / `26.1%`) | Fail (`24t` / `65.2%`) | — | `3/6 → 2/6` | `$0.0283 → $0.1538` (`13` turns `≥100k`): Higher recall (`65.2%`), still missed `open_bank_account_4821` + `close_bank_account_7392`. |
| **`task_073`** *(near-miss)* | Fail (`23t` / `80.0%`) | Fail (`17t` / `90.0%`) | — | **`1/11 → 4/11`** | `$0.1269 → $0.0359`: **Regressed.** Logged `"2025-11-14 (verification time pending)"` without `get_current_time`, missing `log_verification` + `3` credit calls. |
| `task_075` | Fail (`14t` / `36.0%`) | Fail (`18t` / `32.0%`) | — | `2/3 → 1/3` | `$0.0189 → $0.0320`: Unlocked `open_bank_account_4821` but called with wrong account args. |
| **`task_087`** *(near-miss)* | Fail (`38t` / `80.0%`) | Fail (`24t` / `70.0%`) | — | **`2/20 → 8/20`** | `$0.0398 → $0.0289`: **Regressed.** Stopped earlier; missed transaction lookup, dispute, debit closure & reorder. |
| `task_088` | Fail (`17t` / `57.1%`) | Fail (`40t` / `78.6%`) | — | `10/17 → 5/17` | `$0.0195 → $0.0503`: Hit `max_turns=40` (`4` guard triggers); still missed closure, reorder & transfer. |
| **`task_090`** *(near-miss)* | Fail (`27t` / `75.0%`) | Fail (`27t` / `66.7%`) | — | **`1/16 → 1/16`** | `$0.0314 → $0.0342`: **Unchanged.** Still missed `order_debit_card_5739`. |
| **`task_092`** *(near-miss)* | Fail (`39t` / `58.3%`) | Fail (`36t` / `83.3%`) | — | **`2/21 → 3/21`** | `$0.0544 → $0.1383` (`8` turns `≥100k`): **Regressed slightly.** Higher recall (`83.3%`), missed `close_debit_card_4721`, `order_debit_card_5739`, and `transfer_to_human_agents`. |
| `task_096` | Fail (`15t` / `39.1%`) | Fail (`25t` / `52.2%`) | — | `6/12 → 4/12` | `$0.0251 → $0.1550` (`12` turns `≥100k`): Higher recall, still missed credits & discrepancy report (`6.2×` cost). |
| `task_098` | Fail (`9t` / `42.1%`) | Fail (`9t` / `47.4%`) | — | `1/3 → 1/3` | `$0.0112 → $0.0104`: Guard fixed `time_verified`; still recommended wrong referral account tier. |

### Near-Miss Summary (`task_017`, `task_073`, `task_087`, `task_090`, `task_092`)
- Only `task_017` flipped (`Fail → Pass`), recovering the `H0 (low)` baseline result by running `6` `KB_search` queries instead of `2`.
- **Zero (`0 / 4`)** of the multi-step near-miss tasks (`task_073`, `task_087`, `task_090`, `task_092`) flipped to `Pass`: `task_073` (`1 → 4`), `task_087` (`2 → 8`), and `task_092` (`2 → 3`) all increased missed actions, while `task_090` stayed at `1` missed action.

---

## 3. Sanitized Sample Manifest
- Committed under `artifacts/samples/`: [`artifacts/samples/m27_dev_h1_haiku_medium_manifest.sample.json`](../artifacts/samples/m27_dev_h1_haiku_medium_manifest.sample.json)

---

## 4. M3 Freeze Recommendation (Hard-Stop Rule Applied)
- **Recommendation: Freeze `reasoning_effort="low"` (`H1` `configs/m26_dev_h1_haiku_b5plus.json`, paired with `H0` `configs/m26_dev_h0_haiku_baseline.json`) immediately and start M3 (`held_out` × `4` trials).**
- **Why `low` Wins Over `medium`:**
  1. **No genuine `pass^1` breakthrough:** `H1 (medium)` (`3/20`, `15.0%`) only tied `H0 (low)` (`3/20`, `15.0%`) via `task_017` search variance and closed `0 / 4` multi-step near-miss tasks (`task_073`, `task_087`, `task_090`, `task_092`).
  2. **`2.08×` higher cost driven by 100k+ long-context turns:** Thinking tokens + longer trajectories pushed `≥100k`-token turns from `11` (`2` tasks) to `53` (`5` tasks), more than doubling dev spend (`$0.521636 → $1.083536`). On M3 (`120` simulations per arm = `6×` dev), `H1 (medium)` alone would cost `~$6.50` (`~$13+` if paired with `H0 medium`) vs. **`~$3.13`** for `H1 (low)` (`~$6.52` paired `H0 + H1` inside the `$14.14` remaining project budget).
  3. **Worse tail latency and turn exhaustion:** p50 latency increased `+39.9%` (`62.37s → 87.24s`), and `task_088` hit `max_turns=40` (`1 / 20` vs. `0 / 20` on `low`).
