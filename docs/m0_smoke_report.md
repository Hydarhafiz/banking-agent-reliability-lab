# M0 Smoke Test Report (`smoke` Split — 5 Tasks)

## Run Configuration & Metadata
- **Run ID:** `20261125T163215Z_smoke`
- **Git Commit:** `fe794a16a1a673cf4e2de156a416ab3e88b2ae9a`
- **`tau2-bench` Version / Commit:** `v1.0.1` (`fc0055dc4e0a316c3f83133267fbd6faaa770992`)
- **Domain / Retrieval / Trials:** `banking_knowledge` / `bm25` / `1` trial per task (`seed=42`)
- **Agent LLM:** `openrouter/qwen/qwen3.7-flash` (`$0.03` / `$0.13` per 1M prompt/completion tokens)
- **User Simulator LLM:** `openrouter/openai/gpt-5-nano` (`$0.05` / `$0.40` per 1M prompt/completion tokens)
- **Bounds & Budget Guard:** `max_turns=20`, `max_run_cost_usd=$2.00`, `project_cost_ceiling_usd=$20.00`
- **Sanitized Manifest Sample:** [m0_smoke_manifest.sample.json](../artifacts/samples/m0_smoke_manifest.sample.json)

---

## Aggregate Results
- **Tasks Completed / Passed:** **5 / 5** completed, **1 / 5** passed (`20.0%`)
- **Total Tokens:** **2,394,813** (Agent: `2,191,935` prompt + `39,867` completion; User: `101,336` prompt + `61,675` completion)
- **Total Estimated USD Cost:** **`$0.100678`** (`budget_exceeded: false`)
- **API / Transport Errors:** **0** OpenRouter API or HTTP errors

---

## Per-Task Breakdown

| Task ID | Passed | Reward (Basis) | Termination | Agent Turns | Tool Calls | Latency (ms) | Total Tokens | Cost (USD) | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `task_034` | Yes | `1.00` (`ACTION`) | `USER_STOP` | 9 | 4 | 220,016.14 | 89,988 | `$0.012991` | Identity lookup, `KB_search`, and `transfer_to_human_agents` matched golden action criteria. |
| `task_045` | No | `0.00` (`DB`) | `USER_STOP` | 20 | 15 | 119,163.44 | 419,881 | `$0.015820` | Hit `max_turns_reached`; skipped `log_verification` and missed retention/closure discoverable tools. |
| `task_065` | No | `0.00` (`DB`) | `USER_STOP` | 20 | 29 | 180,388.73 | 1,341,658 | `$0.042788` | Hit `max_turns_reached`; repeated identical `KB_search` queries (turns 12–15) and called discoverable tools directly without `call_discoverable_agent_tool`. |
| `task_088` | No | `0.00` (`DB`) | `USER_STOP` | 16 | 11 | 162,287.23 | 256,903 | `$0.013213` | Called `log_verification` with guessed timestamp (`10:30:00 EST`) instead of `get_current_time()` (`03:40:00 EST`), and stopped before dispute/card-reissue tools. |
| `task_098` | No | `0.00` (`DB`) | `USER_STOP` | 17 | 6 | 279,177.45 | 286,383 | `$0.015866` | Verified user, but did not call `get_referrals_by_user` or `submit_referral`. |

---

## Observed OpenRouter Model & Provider Quirks

1. **LiteLLM Cost Map Gap for `openrouter/openai/gpt-5-nano`:**
   `tau2`'s built-in `get_response_cost()` logged `This model isn't mapped yet. model=gpt-5-nano, custom_llm_provider=openrouter` and returned `$0.00` on every user simulator turn. Our harness fallback pricing using live OpenRouter `/api/v1/models` rates (`$0.05` / `$0.40` per 1M) preserved accurate USD spend tracking.
2. **Reasoning/Completion Token Overhead & Latency (`gpt-5-nano`):**
   `openrouter/openai/gpt-5-nano` emitted substantial completion tokens relative to short user utterances (e.g., `25,863` completion tokens on `task_034` and `13,614` on `task_098`), driving multi-minute per-task latencies (`119s–279s`). It also occasionally wrote polite closing replies before finally emitting `###STOP###` (e.g., `task_098` ran 17 agent turns).
3. **Context Growth & Redundant BM25 Queries (`qwen/qwen3.7-flash`):**
   On `task_065`, `openrouter/qwen/qwen3.7-flash` issued 29 `KB_search` calls—including four consecutive identical queries on turns 12–15—expanding agent prompt tokens to `1,320,554` for that single task and hitting `max_turns=20`.
4. **Discoverable-Tool Protocol Errors (`qwen/qwen3.7-flash`):**
   The baseline agent occasionally invoked discoverable tool names directly as top-level functions (e.g., `open_bank_account_4821` in `task_065`) or called `call_discoverable_agent_tool` before `unlock_discoverable_agent_tool` (`task_088` turn 6).
5. **No API / Transport Failures:**
   All 5 tasks ran end-to-end with zero HTTP, rate-limit, or JSON tool-parsing crashes.
