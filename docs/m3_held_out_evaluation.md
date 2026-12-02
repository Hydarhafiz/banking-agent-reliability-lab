# Milestone 3: Frozen Held-Out Evaluation (`H0` vs. `H2`, 30 Tasks × 4 Trials) & Portfolio Case Study

## Executive Summary

On the untouched `30`-task `held_out` split (`4` trials per task = `120` simulations per arm, `240` total), the frozen **`H2`** configuration (`Claude Haiku 5.5` `low` + `qwen_embeddings` dense retrieval + M2.6 Python-only guardrails) outperformed the unguarded **`H0`** baseline (`Claude Haiku 5.5` `low` + `bm25`, all guardrails OFF) across **reliability, tool-protocol hygiene, and unit economics**:

- **Higher Repeatability Across All `pass^k` Horizons:** `H2` lifted **`pass^1`** from **`15 / 120` (`12.50%`)** to **`21 / 120` (`17.50%`)** (`+5.00 pp`, `+40.0%` relative), doubled **`pass^4`** from **`1 / 30` (`3.33%`)** to **`2 / 30` (`6.67%`)**, lifted **`>= 1 / 4` tasks** from **`8 / 30` (`26.67%`)** to **`10 / 30` (`33.33%`)**, and won **`7` vs. `4`** in the paired task-level breakdown (`19` tied: `1` passing `4/4`, `18` failing `0/4`).
- **`100%` Tool-Protocol Hygiene & Guardrail Recovery:** `H2` eliminated all **`26`** direct unknown-tool simulations and **`5`** un-unlocked discoverable-tool simulations seen in `H0` (`26 / 5 → 0 / 0`), achieving **`126 / 126` (`100.0%`)** guardrail recoveries with **`0` false blocks** and cutting `log_verification` misses by **`72.3%`** (`47 → 13`).
- **`48.1%` Lower Cost per Successful Simulation:** By curbing runaway `>=100k`-token search loops (`264 → 137` long-context turns, `-48.1%`) and lifting pass count, `H2` cut completed-run billed USD spend **`-27.4%`** (**`$3.829694`** vs. **`$5.274780`**) and nearly halved **actual cost per successful simulation** from **`$0.351652`** to **`$0.182366`** (`-48.1%`).
- **Honest Trade-offs & Remaining Ceiling:** `H2` increased p50/p95 wall-clock latency (`79.95s / 137.95s → 111.49s / 220.84s`) due to in-turn guardrail recovery round-trips and per-query dense embedding calls; `95%` Wilson confidence intervals still overlap at `N = 30` tasks / `120` trials; `18 / 30` complex tasks remained `0 / 4` in both arms; and `23` `H2` simulations still slipped non-timestamp prose strings (`"pending"`, `"{{current time}}"`, `"now"`) past `ungrounded_timestamp_guard`.

> [!NOTE]
> **Scope Disclaimer:** This evaluation measures a stratified **`30`-task `held_out` subset** of `tau2-bench` `v1.0.1` (`banking_knowledge` domain, `97` total tasks) defined in [`configs/task_splits.json`](../configs/task_splits.json). It is a controlled internal head-to-head evaluation, **not** an official full-benchmark `tau2-bench` leaderboard submission.

---

## 1. Frozen Experimental Contract & Audit Provenance

| Contract Dimension | `H0` Control (`m3_held_out_h0_baseline`) | `H2` Candidate (`m3_held_out_h2_dense_guarded`) |
| --- | --- | --- |
| **Config File** | [`configs/m3_held_out_h0_baseline.json`](../configs/m3_held_out_h0_baseline.json) | [`configs/m3_held_out_h2_dense_guarded.json`](../configs/m3_held_out_h2_dense_guarded.json) |
| **Repository Commit SHA** | `199857685d10aaa4a99280e17bb0a3a6cf548854` | `199857685d10aaa4a99280e17bb0a3a6cf548854` |
| **Frozen `src/agent_core/` Tree SHA** | `d5a87ac4123ca7dabf73c2069d636ea63145ff92` | `d5a87ac4123ca7dabf73c2069d636ea63145ff92` |
| **Last `src/agent_core/` Commit SHA** | `d428b861dc676d6d1581a105c0bea0c0a1aa62e1` (M2.6) | `d428b861dc676d6d1581a105c0bea0c0a1aa62e1` (M2.6) |
| **`tau2-bench` Pin / Commit** | `v1.0.1` (`fc0055dc4e0a316c3f83133267fbd6faaa770992`) | `v1.0.1` (`fc0055dc4e0a316c3f83133267fbd6faaa770992`) |
| **Split & Trial Design** | `held_out` (`30` tasks × `4` trials = `120` sims) | `held_out` (`30` tasks × `4` trials = `120` sims) |
| **Deterministic Seeds** | `42, 43, 44, 45` (`seed + trial_idx`) | `42, 43, 44, 45` (`seed + trial_idx`) |
| **Agent LLM & Params** | `openrouter/anthropic/claude-haiku-5.5` (`temperature=None`, `reasoning_effort="low"`, OpenRouter Anthropic `cache_control`) | Identical |
| **User Simulator** | `openrouter/openai/gpt-4.1-mini` (`temperature=0.0`, `validate_communication=False`) | Identical |
| **Turn & Step Caps** | `max_turns=40`, `orchestrator_max_steps=200` | Identical |
| **Retrieval Config** | `bm25` (`task=None` isolation) | `qwen_embeddings` (`qwen3-embedding-8b`, disk cache hit on `698` docs, `task=None` isolation) |
| **Guardrails** | ALL OFF (`tool_protocol_grounding=false`) | Frozen M2.6 Python-only ON (`direct_unknown_tool`, `un_unlocked_discoverable_tool`, `duplicate_mutating_call`, `duplicate_search_blocker`, backoff `consecutive_search_cap=4`/`backoff=2`, `ungrounded_timestamp_guard=true`; `tool_protocol_grounding=false`) |
| **Firewall Unlock** | `allow_held_out_eval: true` + `--confirm-frozen-held-out-eval` | Identical |
| **Run Completion & Resumes** | `120 / 120` completed (`0` errors in final manifest); initial `$5.00` cap stopped at `110/120` (`$5.006057`) after `1` OpenRouter disconnect (`task_054` t1, `$0.005642`) and `1` budget abort (`task_071` t3, `$0.193036`); cap raised to `$6.00` with user approval and resumed cleanly to `120/120` via `--resume-dir` | `120 / 120` completed in one uninterrupted pass (`0` errors, `0` retries, `$3.829694` under `$5.00` cap) |

---

## 2. Headline Side-by-Side Comparison (`H0` vs. `H2`, 120 Simulations per Arm)

| Metric Group & Indicator | `H0` (`bm25`, Unguarded) | `H2` (`qwen_embeddings`, Guarded) | Delta (`H2` vs. `H0`) |
| --- | ---: | ---: | ---: |
| **1. Repeatability (`pass^k`)** | | | |
| **`pass^1` (Raw / %)** | `15 / 120` (`12.50%`) | **`21 / 120` (`17.50%`)** | **`+6` sims (`+5.00 pp`, `+40.0%` rel.)** |
| **`pass^1` 95% Wilson CI** | `[7.72%, 19.60%]` | `[11.74%, 25.28%]` | Overlapping at `N=120` |
| **`pass^2`** | `6.11%` | **`10.00%`** | **`+3.89 pp`** |
| **`pass^3`** | `4.17%` | **`7.50%`** | **`+3.33 pp`** |
| **`pass^4` (All `4/4` Trials, Raw / %)** | `1 / 30` (`3.33%`) | **`2 / 30` (`6.67%`)** | **`+1` task (`+3.34 pp`, `2.0×`)** |
| **`pass^4` 95% Wilson CI** | `[0.59%, 16.67%]` | `[1.85%, 21.32%]` | Overlapping at `N=30` |
| **`at_least_1_of_4` (`>= 1/4` Trials)** | `8 / 30` (`26.67%`) | **`10 / 30` (`33.33%`)** | **`+2` tasks (`+6.66 pp`)** |
| **Paired Task Breakdown (`H2` vs. `H0`)** | — | `7` more passes / `19` tied (`1` @ `4/4`, `18` @ `0/4`) / `4` fewer passes | **`+3` net tasks** |
| **2. Grading & Partial Step Progress** | | | |
| **`ACTION` Basis (`3` tasks × `4` = `12` sims)** | `6 / 12` (`50.00%`), `1` @ `4/4`, `2` @ `>=1/4` | **`7 / 12` (`58.33%`)**, `1` @ `4/4`, `2` @ `>=1/4` | **`+1` sim (`+8.33 pp`)** |
| **`DB` Basis (`27` tasks × `4` = `108` sims)** | `9 / 108` (`8.33%`), `0` @ `4/4`, `6` @ `>=1/4` | **`14 / 108` (`12.96%`)**, **`1` @ `4/4`**, **`8` @ `>=1/4`** | **`+5` sims (`+4.63 pp`)** |
| **Expected-Action Completion (Mean / Median)\*** | `48.21%` / `50.00%` | **`51.94%` / `54.55%`** | **`+3.73 pp` / `+4.55 pp`** |
| **3. Execution Hygiene & Guardrails** | | | |
| **Sims with Direct Unknown Tool Calls (Leaked)** | `26 / 120` (`21.67%`) | **`0 / 120` (`0.00%`)** | **`-26` (`100%` eliminated)** |
| **Sims with Un-Unlocked Discoverable Calls (Leaked)** | `5 / 120` (`4.17%`) | **`0 / 120` (`0.00%`)** | **`-5` (`100%` eliminated)** |
| **Sims with Premature Zero-Mutating Stops** | **`2 / 120` (`1.67%`)** | `5 / 120` (`4.17%`) | `+3` (all in `task_007`, `task_024`) |
| **Sims Hitting `max_turns=40`** | **`0 / 120` (`0.00%`)** | `2 / 120` (`1.67%`) | `+2` (`task_080` trials 1 & 3) |
| **Guard Triggers (Total / Recovered / Rate / False)** | `0 / 0 / N/A / 0` | **`126 / 126 / 100.0% / 0`** | `126` clean interventions |
| — *`direct_unknown_tool`* | `0` | `50` (`50 / 50` recovered) | Intercepted before `tau2` |
| — *`ungrounded_timestamp`* | `0` | `39` (`39 / 39` recovered) | Cut `log_verification` misses `47→13` |
| — *`un_unlocked_discoverable_tool`* | `0` | `19` (`19 / 19` recovered) | Intercepted before `tau2` |
| — *`consecutive_search_cap`* | `0` | `18` (`18 / 18` recovered) | Fired on `task_064, 069, 071` |
| — *`duplicate_search` / `duplicate_mutating_call`* | `0` / `0` | `0` / `0` | — |
| **Required-Doc Recall (Macro / Micro)** | `65.73%` / `62.77%` | **`68.29%`** / `62.77%` | `+2.56 pp` macro / `0.00 pp` micro |
| **4. Production Economics & Latency** | | | |
| **p50 / p95 / Mean Latency (s)** | **`79.95s` / `137.95s` / `81.34s`** | `111.49s` / `220.84s` / `117.43s` | `+31.54s` p50 / `+82.89s` p95 |
| **Total Tokens** | `107,461,328` | **`95,086,118`** | **`-11.5%` tokens** |
| **Prompt Cache Hit Rate %** | **`92.30%`** | `92.12%` | `-0.18 pp` |
| **`>= 100k` Turn Warnings (Sims / Turns)** | `22` sims / `264` turns | **`16` sims / `137` turns** | **`-27.3%` sims / `-48.1%` turns** |
| **Uncached Estimated Cost (USD)** | `$12.142891` | **`$10.911496`** | `-10.1%` |
| **Actual Billed Cost (Completed Manifest, USD)** | `$5.274780`† | **`$3.829694`** | **`-$1.445086` (`-27.4%`)** |
| **Mean Billed Cost per Attempted Sim (USD)** | `$0.043956` | **`$0.031914`** | **`-27.4%`** |
| **Actual Cost per Successful Sim (USD)** | `$0.351652` | **`$0.182366`** | **`-$0.169286` (`-48.1%`)** |

*\*Expected-action completion rate (`reward_info.action_checks` matched fraction) is an **internal diagnostic metric only, NOT a pass score**. Note that `DB`-graded tasks such as `task_015` can pass `DB` state checks (`reward=1.0`) even when strict action-argument checks report `0.0%`.*  
*†Note on `H0` interrupted retry spend: Including the two interrupted `H0` attempts before `--resume-dir` (`task_054` trial 1 OpenRouter disconnect `$0.005642` + `task_071` trial 3 initial `$5.00` budget abort `$0.193036` = `$0.198678`), total OpenRouter spend for `H0` was **`$5.473458`** (`$0.364897` per successful simulation including retries), bringing total M3 OpenRouter spend to **`$9.303152`** (`$9.104474` completed manifests) and cumulative M0–M3 actual spend to **`$16.426005`** of the `$20.00` project ceiling (`$3.573995` remaining).*

---

## 3. Per-Task Held-Out Trial Grid (`30` Tasks × `4` Trials)

| Task ID | Basis | `H0` (`/4`) | `H2` (`/4`) | Delta | Action Comp. (`H0 → H2`)\* | Doc Recall (`H0 → H2`) | `H2` Guards | Outcome Summary |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `task_015` | `DB` | `0/4` | **`4/4`** | **`+4`** | `0.0% → 0.0%`\* | `80.0% → 100.0%` | `0` | **`H2` clear retrieval win:** `bm25` missed `Platinum Rewards Card` referral rule; dense hit `100%` & gave `get_referral_link` every trial. |
| `task_089` | `DB` | `0/4` | **`2/4`** | **`+2`** | `51.9% → 78.9%` | `65.0% → 82.5%` | `5` | `H2` lifted recall `+17.5 pp`, recovered `ungrounded_timestamp` & `un_unlocked_discoverable_tool`, closed 2/4 multi-step debit workflows. |
| `task_010` | `DB` | `1/4` | **`2/4`** | **`+1`** | `37.5% → 75.0%` | `75.0% → 100.0%` | `4` | `H2` hit `100%` doc recall and doubled action completion. |
| `task_018` | `DB` | `0/4` | **`1/4`** | **`+1`** | `15.6% → 25.0%` | `52.5% → 52.5%` | `1` | `H2` closed 1 trial; `H0` failed all 4. |
| `task_035` | `ACTION` | `2/4` | **`3/4`** | **`+1`** | `66.7% → 83.3%` | `50.0% → 75.0%` | `0` | `H2` lifted recall `+25.0 pp` and closed 3/4. |
| `task_064` | `DB` | `0/4` | **`1/4`** | **`+1`** | `56.3% → 75.0%` | `62.5% → 64.1%` | `13` | `H2` recovered `consecutive_search_cap` cleanly on trial 2 to pass. |
| `task_076` | `DB` | `1/4` | **`2/4`** | **`+1`** | `58.3% → 91.7%` | `52.1% → 39.6%` | `1` | `H2` lifted action completion `+33.4 pp` and passed 2/4. |
| `task_033` | `ACTION` | `4/4` | `4/4` | `0` | `100.0% → 100.0%` | `100.0% → 100.0%` | `1` | Tied `pass^4` (`100%` in both arms). |
| `task_007` | `DB` | **`3/4`** | `1/4` | `-2` | `75.0% → 25.0%` | `56.3% → 50.0%` | `0` | Zero guardrails fired; card-recommendation ranking / user-tool variance. |
| `task_024` | `DB` | **`2/4`** | `1/4` | `-1` | `50.0% → 25.0%` | `41.7% → 66.7%` | `0` | Zero guardrails fired; early transfer-vs-apply variance on new customer flow. |
| `task_056` | `DB` | **`1/4`** | `0/4` | `-1` | `75.0% → 43.8%` | `79.2% → 68.8%` | `3` | Multi-step discoverable tool chain (`#599` task-file diff present). |
| `task_072` | `DB` | **`1/4`** | `0/4` | `-1` | `38.9% → 25.0%` | `61.1% → 50.0%` | `2` | Missed unlock/action chain in `H2` trials. |
| `task_022` | `DB` | `0/4` | `0/4` | `0` | `25.0% → 22.9%` | `44.2% → 40.4%` | `2` | Tied `0/4`. |
| `task_026` | `DB` | `0/4` | `0/4` | `0` | `22.7% → 29.6%` | `53.1% → 68.8%` | `1` | Tied `0/4`; `+15.6 pp` recall improvement in `H2`. |
| `task_047` | `DB` | `0/4` | `0/4` | `0` | `41.7% → 56.7%` | `56.3% → 66.7%` | `6` | Tied `0/4`; `+15.0 pp` action completion in `H2`. |
| `task_050` | `DB` | `0/4` | `0/4` | `0` | `42.3% → 42.3%` | `66.7% → 66.7%` | `4` | Tied `0/4`. |
| `task_052` | `DB` | `0/4` | `0/4` | `0` | `61.5% → 61.5%` | `71.4% → 57.1%` | `4` | Tied `0/4`. |
| `task_053` | `DB` | `0/4` | `0/4` | `0` | `60.9% → 68.8%` | `80.6% → 83.3%` | `1` | Tied `0/4` (`#599` task-file diff present). |
| `task_054` | `DB` | `0/4` | `0/4` | `0` | `86.8% → 63.2%` | `100.0% → 88.9%` | `3` | Tied `0/4`. |
| `task_055` | `DB` | `0/4` | `0/4` | `0` | `46.9% → 37.5%` | `68.8% → 75.0%` | `1` | Tied `0/4`. |
| `task_068` | `DB` | `0/4` | `0/4` | `0` | `46.4% → 60.7%` | `60.9% → 57.8%` | `2` | Tied `0/4`; `+14.3 pp` action completion in `H2`. |
| `task_069` | `DB` | `0/4` | `0/4` | `0` | `50.0% → 39.3%` | `52.6% → 48.7%` | `6` | Tied `0/4`. |
| `task_071` | `DB` | `0/4` | `0/4` | `0` | `45.8% → 41.7%` | `58.3% → 65.8%` | `3` | Tied `0/4`; `H0` spent `$0.185`–`$0.193`/trial on `>=100k` turns. |
| `task_077` | `DB` | `0/4` | `0/4` | `0` | `47.0% → 70.0%` | `75.0% → 85.4%` | `11` | Tied `0/4`; `+23.0 pp` action completion in `H2`. |
| `task_078` | `DB` | `0/4` | `0/4` | `0` | `34.1% → 51.1%` | `72.7% → 79.6%` | `14` | Tied `0/4`; `+17.0 pp` action completion in `H2`. |
| `task_080` | `DB` | `0/4` | `0/4` | `0` | `63.2% → 74.3%` | `54.0% → 52.6%` | `9` | Tied `0/4`; `H2` hit `max_turns=40` on trials 1 & 3 during long multi-card check. |
| `task_083` | `ACTION` | `0/4` | `0/4` | `0` | `35.0% → 52.5%` | `78.6% → 92.9%` | `14` | Tied `0/4` (`#599` diff present); `+17.5 pp` action completion in `H2`. |
| `task_084` | `DB` | `0/4` | `0/4` | `0` | `48.5% → 58.8%` | `90.0% → 82.5%` | `11` | Tied `0/4` (`#599` diff present); `+10.3 pp` action completion in `H2`. |
| `task_095` | `DB` | `0/4` | `0/4` | `0` | `44.4% → 36.1%` | `55.0% → 41.7%` | `2` | Tied `0/4`. |
| `task_100` | `DB` | `0/4` | `0/4` | `0` | `18.8% → 43.8%` | `58.3% → 45.8%` | `2` | Tied `0/4`; `+25.0 pp` action completion in `H2`. |

---

## 4. Aggregate Failure Themes & Known Limitations

1. **Multi-Step `DB` Execution & Discoverable-Tool Chains (`18 / 30` Tasks Tied at `0 / 4`):**
   - While `H2` lifted failed-run partial progress substantially (`>= 50%` expected-action completion rose from `45 / 105` [`42.9%`] in `H0` to `60 / 99` [`60.6%`] in `H2`, and zero-action failures fell from `18` to `8`), long multi-step `DB` tasks (`open_bank_account_4821`, `get_bank_account_transactions_9173`, `file_debit_card_transaction_dispute_6281`, `get_user_dispute_history_7291`) require exact chaining across `8–20+` actions. Missing a single precondition, fee credit, or account closure causes `DB` hash evaluation (`reward=0.0`) to fail the entire simulation.
2. **Dense Retrieval Ceiling Without Reranking (`62.77%` Micro Recall):**
   - `qwen_embeddings` (`top_k=10`, no reranker) unlocked `task_015` (`0/4 → 4/4`) and lifted macro recall (`65.73% → 68.29%`), but micro recall remained `62.77%` across multi-document tasks—mirroring the M2.8 finding where `golden_retrieval` (`35.0%` `pass^1` on `dev`) still left substantial retrieval headroom above `qwen_embeddings`.
3. **Ungrounded Non-Timestamp Prose Strings in `log_verification` (Frozen Known Limitation):**
   - `ungrounded_timestamp_guard` intercepted **`39`** fabricated/placeholder timestamps (`"2025-01-01 00:00:00"`, `"PLACEHOLDER"`, etc.) in `H2` with `100%` recovery, slashing `log_verification` misses by **`72.3%`** (`47 → 13`). However, **`23` `H2` simulations** (vs. `57` in `H0`) still emitted non-timestamp prose strings (`"pending"`, `"{{current time}}"`, `"{{current_time}}"`, `"Current time needed"`, `"now"`, `"Verified via get_current_time"`) that intentionally fell outside the frozen regex/placeholder list. Per M3 scientific rules, `src/agent_core/` remained 100% frozen and this is logged as a known post-M3 target rather than tuned post-hoc.
4. **Latency vs. Hygiene/Cost Trade-Off:**
   - `H2` raised median latency **`+31.54s`** (`79.95s → 111.49s`) and p95 latency **`+82.89s`** (`137.95s → 220.84s`) despite consuming `11.5%` fewer total tokens. Two mechanisms explain this: `126` extra in-turn guardrail recovery LLM calls and per-query OpenRouter `qwen3-embedding-8b` API latency on `KB_search`.
5. **User-Tool Card-Selection Variance (`task_007`, `task_024`):**
   - Both regressions (`task_007` `3/4 → 1/4`, `task_024` `2/4 → 1/4`) had **`0` guardrail triggers** in `H2`; outcomes hinged on user-simulator phrasing (`gpt-4.1-mini` across seeds `42..45`) and whether `apply_for_credit_card` matched the exact card tier in `KB_search` top-10.
6. **Audited `tau2-bench v1.0.1` Caveats (`#574`, `#599`) & Model Seeding:**
   - As documented in [`docs/m0_benchmark_audit.md`](m0_benchmark_audit.md), `v1.0.1` uses reference-derived `_derive_read_log_allowlist` (`#574`) and exhibits `tasks/task_*.json` vs. `tasks.json` differences (`#599`) on `4` tasks in `held_out` (`task_053`, `task_056`, `task_083`, `task_084`). All M0–M3 evaluations consistently use `tau2`'s runtime `tasks/task_*.json` loader without patching upstream `v1.0.1`. Additionally, `Orchestrator(seed=42..45)` seeds `UserSimulator` (`gpt-4.1-mini`), while `claude-haiku-5.5` samples naturally across trials.

---

## 5. Plain-English Engineering Verdict (`M0 → M3`)

1. **What `H2` Proved on Frozen `held_out` Data:**
   Moving from an unguarded `bm25` baseline (`H0`) to semantic dense retrieval plus deterministic Python-only guardrails (`H2`) produced **real, out-of-sample gains**: `+40%` higher relative per-trial pass rate (`12.50% → 17.50%`), double the `4/4` all-trial consistency (`3.33% → 6.67%`), **zero** tool-schema/unlock errors reaching the environment (`26/5 → 0/0`), **`100%` (`126/126`) guardrail recovery with zero false blocks**, `48.1%` fewer `>=100k` long-context turns, and **`48.1%` lower OpenRouter cost per successful simulation (`$0.3517 → $0.1824`)**.
2. **What Remained Unsolved:**
   Even with `H2`, absolute `pass^4` (`6.67%`) remains low on complex banking workflows (`18/30` tasks at `0/4`), 95% confidence intervals overlap at `N=30`, latency increased due to synchronous guardrail retries and remote embedding queries, and non-timestamp prose placeholders (`"now"`, `"{{current time}}"`) remain an open gap in `ungrounded_timestamp_guard`.
3. **What the Full `M0 → M3` Progression Demonstrated:**
   Starting from `5%` `dev` `pass^1` (`M1`, `qwen3.7-flash` + `bm25`), isolating architecture boundaries and trace diagnostics let us: (a) prune prompt bloat (`B1` regression in `M2`) in favor of **non-intrusive Python-only protocol/loop guards** (`B5` in `M2.5`), (b) validate a **model + caching upgrade** (`Claude Haiku 5.5` `low` + `cache_control` in `M2.6`–`M2.7`, rejecting `medium` effort after proving `2.08×` cost without near-miss gains), (c) prove via an **Oracle retrieval gate** (`M2.8`, `7/20 = 35%`) that retrieval was bottlenecking Haiku before adding `qwen_embeddings` (`H2`), and (d) confirm those combined reliability and cost-efficiency gains generalize cleanly on untouched `held_out` tasks (`M3`) without overfitting.

---

## 6. Sanitized Sample Manifests
- [`artifacts/samples/m3_held_out_h0_baseline_manifest.sample.json`](../artifacts/samples/m3_held_out_h0_baseline_manifest.sample.json) (`H0`, `bm25`, `120` simulations)
- [`artifacts/samples/m3_held_out_h2_dense_guarded_manifest.sample.json`](../artifacts/samples/m3_held_out_h2_dense_guarded_manifest.sample.json) (`H2`, `qwen_embeddings`, `120` simulations)
