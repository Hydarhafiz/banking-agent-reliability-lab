# Milestone 2 Ablation & Guardrail Report (`dev` Split — 20 Tasks)

## Executive Summary
- **Fixed Control Variables:** Every run (`B0`–`B4`) used `openrouter/qwen/qwen3.7-flash` (`temperature=0.0`), `openrouter/openai/gpt-4.1-mini` (`temperature=0.0`, `validate_communication=False`), `split="dev"` (`20` tasks), `num_trials=1`, `seed=42`, and `max_turns=20` with zero banking-specific document IDs or preconditions hardcoded in `src/agent_core/`.
- **Isolated Ablation Results:**
  - **`B1` (Tool Protocol & Recovery Guard, `bm25`):** `0 / 20` (`0.0%`) `pass^1` (regressed `task_034` Pass→Fail due to over-eager prompt verification instructions; `3 / 3` Python guard triggers recovered with `0` false blocks, eliminating direct/un-unlocked errors `2→0` and `2→0`, but `0` Fail→Pass flips). **Pruned.**
  - **`B2` (Search-Loop Breaker, `bm25`):** **`3 / 20` (`15.0%`)** `pass^1` (best overall pass rate; flipped `task_004` & `task_098` Fail→Pass, cut `max_turns=20` hits `13→9`, cut tokens `20.3%`, lowest actual cost **`$0.231156`**). **Kept.**
  - **`B3` (`bm25_grep` Retrieval, B0 harness):** **`2 / 20` (`10.0%`)** `pass^1` (flipped `task_004` Fail→Pass, achieved highest macro required-doc recall **`44.37%`**, `+10.75 pp` over `B0`). **Kept.**
- **Combined `B4` (`B2 + B3` without `B1`):** `1 / 20` (`5.0%`) `pass^1`, `43.05%` macro doc recall, `11 / 20` `max_turns=20` hits, `24` guard triggers (`12 / 24` recovered), `$0.278918` actual billed cost (`$0.419142` uncached estimate). `B4` solved `task_005` (`100%` recall, bypassing verification via the retrieved code), but lost `task_004` & `task_034` to stochastic turn/refusal variance and `task_073` to repeated `consecutive_search_cap` retries (`10` triggers).
- **Total M2 Actual OpenRouter Spend:** **`$1.054239`** USD across `B1` (`$0.244300`) + `B2` (`$0.231156`) + `B3` (`$0.299865`) + `B4` (`$0.278918`) (vs. `$1.666334` uncached list-price upper bound; `78.16%–81.23%` prompt cache hit rate).

---

## 1. Side-by-Side Comparison (`B0` vs. `B1` vs. `B2` vs. `B3` vs. `B4`)

| Metric | `B0: Baseline` (`bm25`) | `B1: Tool Guard` (`bm25`) | `B2: Search Breaker` (`bm25`) | `B3: Retrieval` (`bm25_grep`) | `B4: B2 + B3` (`bm25_grep`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Run ID** | `m1_dev_b0_bm25` | `m2_dev_b1_tool_guard` | `m2_dev_b2_search_breaker` | `m2_dev_b3_bm25_grep` | `m2_dev_b4_combined` |
| **`pass^1` (Raw / %)** | `1 / 20` (`5.0%`) | `0 / 20` (`0.0%`) | **`3 / 20` (`15.0%`)** | `2 / 20` (`10.0%`) | `1 / 20` (`5.0%`) |
| **Doc Recall (Macro / Micro)** | `33.62%` / `36.45%` | `38.89%` / `37.93%` | `41.93%` / **`42.86%`** | **`44.37%`** / `38.92%` | `43.05%` / `36.95%` |
| **Tasks Hitting `max_turns=20`** | `13 / 20` | `11 / 20` | **`9 / 20`** | `12 / 20` | `11 / 20` |
| **Direct / Un-unlocked Tool Tasks** | `2` / `2` | **`0` / `0`** | `2` / `5` | `3` / `3` | `3` / `3` |
| **Guard Triggers (Total / Recovered)** | `0 / 0` | `3 / 3` | `13 / 8` | `0 / 0` | `24 / 12` |
| **p50 / p95 Latency (s)** | `108.95s` / `142.28s` | `85.76s` / `165.34s` | `94.63s` / `137.01s` | `97.36s` / **`134.02s`** | **`86.13s`** / `147.96s` |
| **Total Tokens** | `8,484,813` | `7,774,588` | **`6,761,695`** | `8,513,480` | `7,876,015` |
| **Prompt Cache Hit Rate %** | `N/A` (pre-M2 logging) | **`81.23%`** | `80.17%` | `79.67%` | `78.16%` |
| **Actual Billed Cost (USD)** | `$0.448542`* | `$0.244300` | **`$0.231156`** | `$0.299865` | `$0.278918` |
| **Uncached Estimate (USD)** | `$0.448542`* | `$0.414607` | **`$0.396512`** | `$0.436073` | `$0.419142` |

*\*Note: `B0` ran in M1 before cached-token / `user_usd` `raw_data` accounting was added; `B0`'s agent cost reflected LiteLLM response cost while its user cost (`$0.194372`) used the uncached list-price fallback.*

### Guardrail Trigger Breakdown
- **`B1` (`3` total, `3/3` recovered, `0` false blocks):**
  - `direct_unknown_tool`: `2` (`task_046` and `task_065` both called `get_all_user_accounts_by_user_id_3847` directly; both intercepted and recovered cleanly via `unlock_discoverable_agent_tool`).
  - `un_unlocked_discoverable_tool`: `1` (`task_090` called `call_discoverable_agent_tool("get_all_user_accounts_by_user_id_3847")` before unlocking; intercepted and recovered cleanly).
  - `duplicate_mutating_call`: `0`.
- **`B2` (`13` total, `8/13` recovered, `0` false blocks on productive tasks):**
  - `duplicate_search`: `3` (`task_044`, `task_058`, `task_065` — `3/3` recovered cleanly).
  - `consecutive_search_cap`: `10` (`task_004`: `1`, `task_029`: `2`, `task_058`: `1`, `task_073`: `5`, `task_096`: `1`). On `task_073`, the agent ignored the cap 4 times (`turns 9–12`) before calling a read tool on turn 14.
- **`B4` (`24` total, `12/24` recovered):**
  - `duplicate_search`: `4` (`task_058`: `2`, `task_087`: `2` — all genuine duplicate queries).
  - `consecutive_search_cap`: `20` (`task_029`: `1`, `task_058`: `2`, `task_065`: `4`, `task_073`: `10`, `task_090`: `1`, `task_096`: `1`, `task_098`: `1`).
  - **Notable `B4` Guardrail Friction (`task_073`):** On `task_073`, `consecutive_search_cap` triggered **10 times in a row** (turns 9–18, burning 9 agent turns against `max_turns=20`), including **2 blocks on `grep`** (turns 12 and 18) when the model tried switching from `KB_search` to `grep` without an intervening read/user turn. Because `qwen3.7-flash` refused to read accounts/transactions first and kept retrying searches, each blocked retry still consumed 1 agent turn and dropped `task_073`'s doc recall from `70%` (`B2`) to `10%` (`B4`).

---

## 2. Per-Task Flip Analysis (`Fail→Pass` and `Pass→Fail`)

Only `5` of the `20` `dev` tasks passed in at least one run (`task_004`, `task_005`, `task_034`, `task_098` passed in `B0`/`B2`/`B3`/`B4`; all other `16` tasks stayed Fail across all 5 runs):

| Task ID | `B0` | `B1` | `B2` | `B3` | `B4` | Flip & Root-Cause Evidence |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `task_004` | Fail | Fail | **Pass** | **Pass** | Fail | **B2 & B3 Fail→Pass; B4 Fail:** In `B2`, `consecutive_search_cap` broke a 4-turn search loop on turn 5 and the agent selected `account_ownership_dispute`. In `B3`, `KB_search("transfer reason")` achieved `100%` recall. In `B4`, the agent made `0` `KB_search` calls (`0%` recall) and guessed `reason="other"`. |
| `task_005` | Fail | Fail | Fail | Fail | **Pass** | **B4 Fail→Pass:** `B4` searched `"transfer reason enum human agent identity verification"`, achieved `100%` recall, retrieved the special support bypass protocol, called `get_current_time()`, `log_verification`, and `change_user_email` accurately. |
| `task_034` | **Pass** | Fail | **Pass** | **Pass** | Fail | **B1 & B4 Pass→Fail:** In `B1`, the added prompt instruction (*"complete all required verification and action steps before closing"*) caused the agent to refuse transferring an angry customer demanding a human agent (`10` user transfer requests → `###STOP###`). In `B4` (`0` guard triggers), stochastic model/user phrasing led the agent to insist on troubleshooting on turn 2 until the user gave up (`###STOP###`). |
| `task_098` | Fail | Fail | **Pass** | Fail | Fail | **B2 Fail→Pass:** `B2` completed in `10` turns with accurate referral recommendation (`Blue Account`), `get_current_time()`, and `log_verification`. In `B4`, the agent recommended `Light Blue Account` and guessed `log_verification` timestamp (`15:30:00 EST`) before calling `get_current_time()` (`03:40:00 EST`). |

---

## 3. Pruning Rationale & `B4` Selection

### What Was Kept vs. Pruned
1. **Pruned — `B1` (`tool_protocol_grounding` + tool guards):**
   - `B1` scored `0 / 20` (`0.0%`), hurting `pass^1` (`5.0% → 0.0%`) with zero Fail→Pass flips.
   - Specifically, `B1`'s system prompt grounding caused the `task_034` regression by making the agent over-verify during an explicit human-transfer escalation.
   - Although `B1`'s Python guards cleanly caught `3/3` discoverable-tool errors (`0` false blocks), they did not produce a single task pass in isolation, so the full `B1` ablation was pruned per M2's strict evidence rule. *(Future note: testing `B1`'s Python-only guards **without** `tool_protocol_grounding` remains a clean candidate if tool-protocol errors are targeted again, since `B2`/`B3`/`B4` still exhibited `2–3` direct and `3–5` un-unlocked errors.)*
2. **Kept — `B2` (`duplicate_search_blocker` + `consecutive_search_cap=4`):**
   - Tripled `pass^1` (`1/20 → 3/20`, `15.0%`), cut `max_turns=20` hits from `13` to `9`, cut total tokens by `20.3%`, raised mean doc recall (`33.62% → 41.93%`), and reduced actual cost to `$0.231156`.
3. **Kept — `B3` (`bm25_grep`):**
   - Doubled `pass^1` (`1/20 → 2/20`, `10.0%`) and produced the highest macro doc recall (`44.37%`, `+10.75 pp` over `B0`) with zero Pass→Fail regressions. Notably, `qwen3.7-flash` issued `0` `grep` calls in `B3`, so the recall gain came from `bm25_grep`'s retrieval prompt (`classic_rag_bm25.md`) encouraging better `KB_search` queries.

### Is `max_turns=20` Still a Real Bottleneck in `B4`?
**Yes — for complex multi-step tasks, `max_turns=20` remains a real bottleneck, though two distinct causes remain:**
- **Non-looping complex tasks (`6 / 11` max-turn hits in `B4`):** `task_037`, `task_044`, `task_045`, `task_046`, `task_049`, and `task_087` hit `max_turns=20` with **zero** `consecutive_search_cap` triggers (`1–7` `KB_search` calls and `2–6` mutating tool calls). Multi-card closures, fraud disputes + replacements, and verification + discovery chains genuinely require more than `20` turns when `KB_search` takes `3–7` turns.
- **Looping / stalled tasks (`5 / 11` max-turn hits in `B4`):** `task_029`, `task_058`, `task_073`, `task_090`, and `task_096` hit `consecutive_search_cap` (notably `task_073` burning `9` turns retrying blocked searches) or committed repeated direct tool calls (`task_090` had `6` direct discoverable calls).

---

## 4. Readiness Assessment for M3 (`held_out` × 4 Trials)

**Recommendation: Do NOT freeze `B4` as-is for M3 without reviewing two clear findings:**
1. **`B2` (`bm25` + search-loop breaker, `3/20 = 15.0%`, `$0.231`) outperformed `B4` (`bm25_grep` + search-loop breaker, `1/20 = 5.0%`, `$0.279`)** on `pass^1`, `max_turns` hits (`9` vs. `11`), total tokens (`6.76M` vs. `7.88M`), and cost.
2. **Two concrete harness gaps surfaced in `B4`:**
   - **Cap-retry turn burn (`task_073`):** Blocking `consecutive_search_cap` retries repeatedly while incrementing `turn_count` burned `9` turns on `task_073` and blocked legitimate `KB_search -> grep` tool switches.
   - **Pruned Python-only protocol guards:** Because `B1` was pruned wholesale (due to its prompt regression on `task_034`), `B4` still suffered `3` direct-call and `3` un-unlocked discoverable tool errors (`task_046`, `task_090`, `task_092`).
3. **Single-trial stochasticity (`num_trials=1`):** `task_004` (`P` in B2/B3, `.` in B4) and `task_034` (`P` in B0/B2/B3, `.` in B1/B4) show `±1–2` task variance at `num_trials=1`. Deciding whether to freeze `B2` (strongest M2 configuration), adjust `consecutive_search_cap` / `max_turns`, or re-test `B2 + B1 Python-only guards` (without `tool_protocol_grounding`) is the right checkpoint before running `held_out` × 4 trials in M3.
