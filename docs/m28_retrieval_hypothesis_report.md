# Milestone 2.8: Haiku Retrieval Ceiling & OpenRouter Dense/Hybrid Retrieval Report (`dev` Split — 20 Tasks)

## Executive Summary
- **Fixed Control Variables:** All M2.8 runs kept `src/agent_core/` completely frozen (`zero` edits) and held `agent_llm="openrouter/anthropic/claude-haiku-5.5"` (`agent_temperature=null`, `agent_llm_args={"reasoning_effort": "low"}`, OpenRouter Anthropic `cache_control={"type": "ephemeral"}`), `user_llm="openrouter/openai/gpt-4.1-mini"` (`temperature=0.0`, `validate_communication=False`), `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, `max_turns=40`, `orchestrator_max_steps=200`, and `H1` guardrails ON (`tool_protocol_grounding=false`).
- **Step 1 Oracle Gate Verdict (`H1 bm25` vs. `H1 golden_retrieval`) — GO GATE PASSED (`7 / 20` = `35.0%`):**
  - Giving `H1 (low)` the ground-truth required documents via `golden_retrieval` (`role="diagnostic_oracle"`) jumped `pass^1` **3.5×** from **`2 / 20` (`10.0%`)** (`H1 bm25`) to **`7 / 20` (`35.0%`)**, clearing the `>= 6 / 20` (`>= 30%`) GO gate with **`0` regressions** and **`5` pure retrieval-blocked tasks** (`task_017`, `task_029`, `task_058`, `task_073`, `task_098`).
  - Meanwhile, **`13 / 20`** tasks failed even with golden documents inlined, proving that both retrieval *and* multi-step tool/policy execution (plus occasional non-timestamp placeholder strings in `log_verification`) cap Haiku's accuracy.
- **Step 2 Dense & Hybrid Retrieval Results (`H2 qwen_embeddings` vs. `H3 qwen_embeddings_grep`):**
  - **`H2` (`qwen_embeddings`, guarded):** Scored **`2 / 20` (`10.0%`)** `pass^1` (`task_004`, `task_034`), raised macro document recall **`+13.55 pp`** over `H1 (bm25)` (**`62.23%`** vs. `48.68%`), eliminated `>=100k`-token long-context turns (**`0`** tasks / `0` turns), achieved **`20 / 20` (`100%`)** guardrail recoveries with `0` false blocks, and cut actual billed LLM spend **`-13.1%`** below `H1` (**`$0.453232`** vs. `$0.521636`; `$0.226616` per successful task). Initial disk caching of all `698` KB documents under `data/.embeddings_cache/` (`21.84 MB`, `22` OpenRouter batches of `32` docs via `qwen/qwen3-embedding-8b`) cost **`$0.002237`** (`178,550` prompt tokens).
  - **`H3` (`qwen_embeddings_grep`, guarded):** Regressed to **`1 / 20` (`5.0%`)** `pass^1` (`task_004` skipped search and guessed a human-transfer reason), delivered lower macro recall (**`54.04%`**; `grep` was called only `6` times across `5` tasks vs. `109` `KB_search` calls), higher billed cost (**`$0.532163`**), worse p95 latency (`179.57s`), and `2` tasks (`12` turns) `>=100k`.
  - **Why `H2` Did Not Close the `2/20 → 7/20` Oracle Gap:** Even at `62.23%` macro recall, `qwen_embeddings` (`top_k=10`) still missed critical policy/tool docs on `task_017`, `task_029`, `task_058`, `task_073`, and `task_098` (32%–70% recall on four of those five), and Haiku emitted non-timestamp prose strings (`"now"`, `"Verified via get_user_information_by_name; time not yet retrieved"`, `"[current time needed]"`) to `log_verification` on `task_058`, `task_073`, and `task_098`.
- **M3 Freeze Recommendation:** Freeze **`H2` (`configs/m28_dev_h2_dense.json`, `qwen_embeddings` + `H1` guardrails, `reasoning_effort="low"`)** as the winning guarded candidate to run head-to-head against **`H0` (`configs/m26_dev_h0_haiku_baseline.json`, `bm25` unguarded control)** on `held_out` (`30` tasks × `4` trials = `120` simulations/arm; projected **`~$6.11`** combined M3 actual billed USD).
- **Total M2.8 Actual OpenRouter Spend:** **`$1.259389`** USD (`$0.271757` Oracle + `$0.453232` `H2` LLM + `$0.002237` `H2` 698-doc embedding cache + `$0.532163` `H3` LLM; cumulative M0–M2.8 actual spend is **`$7.122853`** of the `$20.00` project ceiling, leaving **`$12.877147`**).

---

## 1. Step 1 Oracle Gate Verdict (`H1 bm25` vs. `H1 golden_retrieval`)

Running `configs/m28_dev_h1_oracle_golden.json` (`retrieval_config="golden_retrieval"`, `role="diagnostic_oracle"`) inlined each task's ground-truth `required_documents` directly into the system prompt while keeping `H1 (low)` guardrails and `src/agent_core/` identical.

- **Gate Result:** **`7 / 20` (`35.0%`)** `pass^1` vs. **`2 / 20` (`10.0%`)** on `H1 (bm25)` → **Cleared the `>= 6 / 20` (`>= 30%`) GO gate.**

### 2×2 Oracle Comparison Matrix (`H1 bm25` vs. `H1 golden_retrieval`)

| Outcome Quadrant | Count | Task IDs | Diagnostic Interpretation |
| --- | ---: | --- | --- |
| **Passed Both** (`H1 bm25` + `Oracle`) | **2** | `task_004`, `task_034` | Solved reliably with or without golden docs. |
| **Passed `Oracle` Only** | **5** | `task_017`, `task_029`, `task_058`, `task_073`, `task_098` | **Retrieval-Blocked on `Haiku (low)`** — Haiku solves these once all required policy docs are present in context (`+25.0 pp` headroom). |
| **Failed Both** | **13** | `task_005`, `task_037`, `task_044`, `task_045`, `task_046`, `task_049`, `task_065`, `task_075`, `task_087`, `task_088`, `task_090`, `task_092`, `task_096` | **Multi-Step Execution / Tool-Arg / Policy / Non-Timestamp Bottleneck** — inlining golden docs alone is insufficient. |
| **Passed `bm25` Only** | **0** | *(none)* | Zero regressions when moving from `bm25` to `golden_retrieval`. |

---

## 2. Side-by-Side Comparison (`H0` vs. `H1` vs. `H2` vs. `H3` vs. `Oracle`)

> [!IMPORTANT]
> `Oracle (golden_retrieval)` is tagged `role: "diagnostic_oracle"` because `tau2-bench` inlines each task's ground-truth `required_documents` into the prompt; it is an upper-bound diagnostic only, not a candidate system score.

| Metric | `H0 (bm25, unguarded)` | `H1 (bm25, guarded)` | `H2 (qwen_embeddings, guarded)` | `H3 (qwen_embeddings_grep, guarded)` | `Oracle (golden_retrieval, diagnostic)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Run ID** | `m26_dev_h0_haiku_baseline` | `m26_dev_h1_haiku_b5plus` | `m28_dev_h2_dense` | `m28_dev_h3_dense_grep` | `m28_dev_h1_oracle_golden` |
| **Role** | `candidate_eval` | `candidate_eval` | `candidate_eval` | `candidate_eval` | `diagnostic_oracle` |
| **`pass^1` (Raw / %)** | **`3 / 20` (`15.0%`)** | `2 / 20` (`10.0%`) | `2 / 20` (`10.0%`) | `1 / 20` (`5.0%`) | **`7 / 20` (`35.0%`)** |
| **Doc Recall (Macro / Micro)** | `54.99%` / `48.77%` | `48.68%` / `46.31%` | **`62.23%`** / `55.67%` | `54.04%` / **`56.65%`** | `N/A` (inlined in prompt) |
| **Tasks Hitting `max_turns` (`40`)** | `0 / 20` | `0 / 20` | `0 / 20` | `0 / 20` | `0 / 20` |
| **Direct / Un-unlocked Tool Tasks** | `1` / `1` | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** | **`0` / `0`** |
| **Guard Triggers (Tot / Rec / False)** | `0 / 0 / 0` | `22 / 22 / 0` | **`20 / 20 / 0`** | `17 / 17 / 0` | `33 / 32 / 0`\* |
| **p50 / p95 Latency (s)** | `65.06s` / **`125.48s`** | **`62.37s`** / `152.30s` | `79.66s` / `138.56s` | `73.88s` / `179.57s` | `50.37s` / `110.39s` |
| **Mean Latency (s)** | **`68.26s`** | `75.88s` | `84.39s` | `87.28s` | `60.27s` |
| **Total Tokens** | **`13,234,283`** | `14,358,013` | `15,234,267` | `15,240,988` | `6,374,654` |
| **Prompt Cache Hit Rate %** | `90.84%` | `92.08%` | `92.43%` | **`92.55%`** | `91.88%` |
| **`>=100k` Turn Warnings (Tasks / Turns)** | `2` tasks (`18` turns) | `2` tasks (`11` turns) | **`0` tasks (`0` turns)** | `2` tasks (`12` turns) | `0` tasks (`0` turns) |
| **Actual Billed LLM Cost (USD)** | `$0.565327` | `$0.521636` | **`$0.453232`**† | `$0.532163` | `$0.271757` |
| **Uncached Estimate (USD)** | **`$1.544270`** | `$1.654119` | `$1.775173` | `$1.777220` | `$0.862537` |
| **Cost per Successful Task (USD)** | **`$0.188442`** | `$0.260818` | **`$0.226616`** *(best guarded)* | `$0.532163` | `$0.038822` |

*\*Note (`Oracle` `33/32` recovered): On `task_073` turn 3, `ungrounded_timestamp_guard` blocked `"2025-12-01 12:00:00 PST"` cleanly; Haiku called `get_current_time()` and logged `2025-11-14 03:40:00 EST` on turn 4, but turn 4 also included a direct call to `get_bank_account_transactions_9173`, causing the agent's next-turn recovery tracker to tally turn 3 as `recovered=False` even though both `log_verification` and the transaction lookup succeeded cleanly (`task_073` passed).*  
*†Note (`H2` embeddings cache): Computing and disk-caching embeddings for all `698` KB documents under `data/.embeddings_cache/` (`21.84 MB`) via `qwen/qwen3-embedding-8b` (`22` batches of `32` docs, `178,550` prompt tokens) added a one-time **`$0.002237`** USD; `H3` hit the disk cache with zero document-indexing spend.*

### Guardrail Breakdown on M2.8 Runs (`0` False Blocks Across All Runs)
- **`H2` (`20 / 20` recovered, `0` false blocks):** `un_unlocked_discoverable_tool` (`6`), `ungrounded_timestamp` (`5`), `consecutive_search_cap` (`5`: `task_017` turn 10, `task_058` turn 5), `direct_unknown_tool` (`3`), `duplicate_search` (`1`).
- **`H3` (`17 / 17` recovered, `0` false blocks):** `direct_unknown_tool` (`7`), `ungrounded_timestamp` (`6`), `consecutive_search_cap` (`3`: `task_058` turn 5), `un_unlocked_discoverable_tool` (`1`).
- **`Oracle` (`33` triggers, `32` tallied recovered, `0` false blocks):** `direct_unknown_tool` (`23`), `ungrounded_timestamp` (`9`), `un_unlocked_discoverable_tool` (`1`).

---

## 3. Per-Task Flip Table (`H0` vs. `H1` vs. `H2` vs. `H3` vs. `Oracle`)

| Task ID | `H0` (`bm25`) | `H1` (`bm25`) | `H2` (`dense`) | `H3` (`dense+grep`) | `Oracle` (`golden`) | Missed Actions (`H1 → H2 → H3 → Oracle`) & Root-Cause Notes |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `task_004` | **Pass** (`100%`) | **Pass** (`100%`) | **Pass** (`100%`) | **Fail** (`0%`) | **Pass** | `0/1 → 0/1 → 1/1 → 0/1`: `H3` skipped `KB_search` and guessed `customer_requests_human_no_specific_reason`. |
| `task_005` | Fail (`100%`) | Fail (`0%`) | Fail (`100%`) | Fail (`0%`) | Fail | `2/3 → 2/3 → 2/3 → 1/3`: All missed `9K2X7M4P1N8Q3R5T6A` special support bypass verification workflow. |
| `task_017` *(Oracle-only)* | **Pass** (`75%`) | Fail (`50%`) | Fail (`50%`) | Fail (`75%`) | **Pass** | `3/4 → 3/4 → 3/4 → 3/4` (`DB: True` in `H0`, `Oracle`): `H1`/`H2`/`H3` missed `submit_cash_back_dispute_0589` user tool trigger. |
| `task_029` *(Oracle-only)* | Fail (`30%`) | Fail (`30%`) | Fail (`40%`) | Fail (`60%`) | **Pass** | `7/8 → 7/8 → 2/8 → 7/8` (`DB: True` in `Oracle`): `H2` missed user dispute tool; `H3` cut misses to `2/8` but missed final DB update. |
| `task_034` | **Pass** (`50%`) | **Pass** (`0%`) | **Pass** (`50%`) | **Pass** (`50%`) | **Pass** | `0/9 → 0/9 → 0/9 → 0/9`: All 5 arms passed (`ACTION` human transfer). |
| `task_037` | Fail (`75%`) | Fail (`75%`) | Fail (`100%`) | Fail (`75%`) | Fail | `4/8 → 4/8 → 4/8 → 4/8`: Even at `100%` recall (`H2`) and `Oracle`, missed `submit_cash_back_dispute_0589` & statement credit. |
| `task_044` | Fail (`33%`) | Fail (`33%`) | Fail (`50%`) | Fail (`67%`) | Fail | `5/10 → 3/10 → 3/10 → 1/10`: `H2`/`H3` improved recall and cut misses (`5 → 3`); `Oracle` missed only `log_verification`. |
| `task_045` | Fail (`64%`) | Fail (`27%`) | Fail (`55%`) | Fail (`55%`) | Fail | `14/15 → 7/15 → 6/15 → 4/15`: `H2`/`H3` doubled recall (`27% → 55%`) and halved missed actions (`14 → 6–7`). |
| `task_046` | Fail (`33%`) | Fail (`67%`) | Fail (`67%`) | Fail (`67%`) | Fail | `2/3 → 2/3 → 2/3 → 1/3`: `H1`/`H2`/`H3` missed `get_user_dispute_history_7291`; `Oracle` missed `log_verification`. |
| `task_049` | Fail (`38%`) | Fail (`38%`) | Fail (`50%`) | Fail (`50%`) | Fail | `10/19 → 6/19 → 8/19 → 6/19`: Multi-card closure eligibility/credit/transfer missed across all 5 arms. |
| `task_058` *(Oracle-only)* | Fail (`20%`) | Fail (`60%`) | Fail (`20%`) | Fail (`40%`) | **Pass** | `3/4 → 2/4 → 1/4 → 0/4`: `Oracle` closed all `4/4` actions cleanly; `H2` logged `time_verified="now"` and missed card application. |
| `task_065` | Fail (`48%`) | Fail (`26%`) | Fail (`57%`) | Fail (`52%`) | Fail | `3/6 → 2/6 → 3/6 → 5/6`: `H2` doubled recall (`26% → 57%`), still missed `open_bank_account_4821` / `close_bank_account_7392`. |
| `task_073` *(Oracle-only)* | Fail (`50%`) | Fail (`80%`) | Fail (`70%`) | Fail (`50%`) | **Pass** | `1/11 → 4/11 → 7/11 → 3/11` (`DB: True` in `Oracle`): `H2` logged prose in `time_verified`; `Oracle` applied exact ATM fee credits. |
| `task_075` | Fail (`32%`) | Fail (`36%`) | Fail (`48%`) | Fail (`56%`) | Fail | `2/3 → 2/3 → 1/3 → 1/3 → 2/3`: `H2`/`H3` lifted recall (`48%–56%`) and cut misses (`2 → 1`), wrong `open_bank_account_4821` tier args. |
| `task_087` | Fail (`70%`) | Fail (`80%`) | Fail (`90%`) | Fail (`80%`) | Fail | `2/20 → 6/20 → 8/20 → 2/20`: `H2` hit `90%` recall but stopped before filing debit dispute/close/reorder. |
| `task_088` | Fail (`50%`) | Fail (`57%`) | Fail (`79%`) | Fail (`71%`) | Fail | `10/17 → 4/17 → 8/17 → 2/17`: `H2` lifted recall `+21.5 pp` (`57% → 79%`) and cut misses `10 → 4`, missed closure & transfer. |
| `task_090` | Fail (`67%`) | Fail (`75%`) | Fail (`75%`) | Fail (`83%`) | Fail | `1/16 → 2/16 → 3/16 → 1/16`: `H2`/`H3`/`Oracle` missed `log_verification` (`"pending"`/non-timestamp) or `order_debit_card_5739`. |
| `task_092` | Fail (`83%`) | Fail (`58%`) | Fail (`83%`) | Fail (`75%`) | Fail | `2/21 → 4/21 → 3/21 → 4/21`: All arms missed `close_debit_card_4721`, `order_debit_card_5739`, and `transfer_to_human_agents`. |
| `task_096` | Fail (`35%`) | Fail (`39%`) | Fail (`30%`) | Fail (`43%`) | Fail | `6/12 → 5/12 → 11/12 → 3/12`: All arms missed savings interest discrepancy credits & report. |
| `task_098` *(Oracle-only)* | Fail (`47%`) | Fail (`42%`) | Fail (`32%`) | Fail (`32%`) | **Pass** | `1/3 → 2/3 → 1/3 → 0/3`: `H1`/`H2`/`H3` missed `Blue Account` referral rule (`32%–42%` recall); `Oracle` passed `3/3` cleanly. |

---

## 4. M3 Freeze Recommendation (`H0` vs. `H2` on `held_out` × 4 Trials)

- **Recommendation: Freeze `H2` (`configs/m28_dev_h2_dense.json`: `qwen_embeddings` + `H1` guardrails, `reasoning_effort="low"`) as the winning guarded candidate and run it head-to-head against `H0` (`configs/m26_dev_h0_haiku_baseline.json`: `bm25`, unguarded control) on `held_out` (`30` tasks × `4` trials = `120` simulations per arm).**
- **Why `H2` Wins Over `H1` and `H3`:**
  1. **Highest macro document recall (`62.23%`):** `+13.55 pp` above `H1 (bm25)` (`48.68%`), `+8.19 pp` above `H3 (qwen_embeddings_grep)` (`54.04%`), and `+7.24 pp` above unguarded `H0` (`54.99%`), while cutting missed actions across complex multi-step tasks (`task_044`, `task_045`, `task_049`, `task_065`, `task_075`, `task_088`, `task_096`).
  2. **Lowest billed cost among all `dev` candidate arms (`$0.453232`):** `-13.1%` cheaper than `H1` (`$0.521636`), `-14.8%` cheaper than `H3` (`$0.532163`), and `-19.8%` cheaper than `H0` (`$0.565327`), with `$0.226616` cost per successful task and **`0` turns crossing the `100k` long-context pricing tier**.
  3. **Clean tool protocol & zero guardrail regressions:** `0 / 0` direct/un-unlocked tool errors, `0 / 20` `max_turns` hits, `20 / 20` (`100%`) guardrail recoveries with `0` false blocks, and `92.43%` prompt cache hit rate.
  4. **`H3` (`qwen_embeddings_grep`) is pruned:** Adding `grep` dropped `pass^1` to `1 / 20` (`5.0%`), lowered macro recall (`54.04%`), saw minimal `grep` adoption (`6` calls total), raised billed cost (`+17.4%` vs. `H2`), and reintroduced `12` `>=100k` turns.
- **Projected M3 Cost (`30` `held_out` tasks × `4` trials = `120` simulations/arm = `6×` dev):**
  - **`H2` (`qwen_embeddings`, guarded):** `6 × $0.453232` ≈ **`~$2.72`** USD actual billed (document embeddings are already disk-cached in `data/.embeddings_cache/`).
  - **`H0` (`bm25`, unguarded control):** `6 × $0.565327` ≈ **`~$3.39`** USD actual billed.
  - **Combined Head-to-Head M3 Spend (`H0` + `H2`):** **`~$6.11`** USD projected actual billed, fitting comfortably inside the **`$12.88`** remaining project budget (`$7.122853` spent across M0–M2.8 of the `$20.00` ceiling).

---

## 5. Sanitized Sample Manifests
- [`artifacts/samples/m28_dev_h1_oracle_golden_manifest.sample.json`](../artifacts/samples/m28_dev_h1_oracle_golden_manifest.sample.json) (`Oracle`, `golden_retrieval`, `diagnostic_oracle`)
- [`artifacts/samples/m28_dev_h2_dense_manifest.sample.json`](../artifacts/samples/m28_dev_h2_dense_manifest.sample.json) (`H2`, `qwen_embeddings`, `candidate_eval`)
- [`artifacts/samples/m28_dev_h3_dense_grep_manifest.sample.json`](../artifacts/samples/m28_dev_h3_dense_grep_manifest.sample.json) (`H3`, `qwen_embeddings_grep`, `candidate_eval`)
