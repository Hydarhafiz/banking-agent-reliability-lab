# banking-agent-reliability-lab

`banking-agent-reliability-lab` is a reproducible evaluation workbench for testing and improving a policy-aware banking customer support agent. It runs simulated customer conversations against Sierra Research's `tau2-bench` benchmark (`banking_knowledge` domain, pinned to `v1.0.1`), enforces strict USD spend ceilings and a protected held-out test split, and produces per-task traces, OpenRouter cached cost metrics, and offline failure diagnostics so reliability fixes are driven by measured evidence.

## How It Works

```mermaid
flowchart LR
    CFG["configs/*.json"] --> RUN["eval_harness/runner.py"]
    RUN --> ADP["eval_harness/tau2_adapter.py"]
    ADP --> CORE["agent_core/ (Agent + Guardrails)"]
    CORE --> GRD["agent_core/guardrails.py"]
    ADP --> TAU["tau2-bench v1.0.1"]
    RUN --> ART["artifacts/runs/"]
    ART --> DIAG["eval_harness/diagnostics.py"]
```

## Frozen Held-Out Evaluation (`30` `held_out` Tasks × `4` Trials = `240` Simulations)

> [!NOTE]
> These results evaluate a stratified **`30`-task `held_out` subset** of `tau2-bench` `v1.0.1` (`banking_knowledge` domain) with `src/agent_core/` 100% frozen (`d5a87ac4`); they are an internal controlled comparison, not an official full-benchmark leaderboard score.

| Arm | Retrieval & Guardrails | `pass^1` (`120` sims) | `pass^2` / `pass^3` | `pass^4` (`30` tasks) | `>= 1/4` Tasks | Leaked Direct / Un-Unlocked | Guard Recoveries | `>=100k` Turns | Actual Billed USD | Cost / Success |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **`H0`** (Control) | `bm25`, all guardrails OFF | `15/120` (`12.50%`) | `6.11%` / `4.17%` | `1/30` (`3.33%`) | `8/30` (`26.67%`) | `26` / `5` | `0 / 0` | `264` | `$5.274780`\* | `$0.351652` |
| **`H2`** (Candidate) | `qwen_embeddings`, frozen M2.6 Python guards ON | **`21/120` (`17.50%`)** | **`10.00%` / `7.50%`** | **`2/30` (`6.67%`)** | **`10/30` (`33.33%`)** | **`0` / `0`** | **`126 / 126` (`100%`)** | **`137`** | **`$3.829694`** | **`$0.182366`** |

*\*`H0` completed-run manifest billed `$5.274780` (`$5.473458` including `$0.198678` from 2 interrupted attempts before `--resume-dir` after raising the `H0` cap from `$5.00` to `$6.00` with user approval). `H2` completed `120/120` in one pass with `0` errors (`$0.000000` embedding cache hit). See [docs/m3_held_out_evaluation.md](docs/m3_held_out_evaluation.md) for 95% Wilson CIs, `reward_basis` (`DB` vs. `ACTION`) breakdown, latency trade-offs (`79.95s → 111.49s` p50), 30-task paired grid, and known limitations.*

## Full Progression (`M0 → M3`)

| Milestone | Scope & Key Arm | Split (Sims) | `pass^1` | Doc Recall (Macro) | Hygiene / Guardrails | Actual Billed USD |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **M0** | Smoke (`qwen3.7-flash`, `bm25`, `20t`) | `smoke` (`5`) | `1/5` (`20.0%`) | — | Baseline wiring & firewall | `$0.100678` |
| **M1** | Clean baseline `B0` (`bm25`, `gpt-4.1-mini` user, `20t`) | `dev` (`20`) | `1/20` (`5.0%`) | `33.62%` | `13/20` max-turns; unguarded | `$0.448542` |
| **M2** | `B2` Search-loop breaker (`bm25`, `20t`) | `dev` (`20`) | `3/20` (`15.0%`) | `41.93%` | `9/20` max-turns; `8/13` recovered | `$0.231156` |
| **M2.5** | `B5` (`40t`, `200` steps, Python `B1`+backoff `B2`) | `dev` (`20`) | `1/20` (`5.0%`) | `40.95%` | `0/0` tool errors; `32/36` recovered | `$0.431932` |
| **M2.6** | `H0` (`Haiku 5.5 low`, `bm25`, unguarded) vs. `H1` (+timestamp guard) | `dev` (`20`) | `3/20` (`15.0%`) / `2/20` (`10.0%`) | `54.99%` / `48.68%` | `1/1` → `0/0` errors; `22/22` recovered | `$0.565327` / `$0.521636` |
| **M2.7** | `H1 (medium)` single-variable effort check | `dev` (`20`) | `3/20` (`15.0%`) | `66.99%` | `53` turns `≥100k` (`2.08×` cost → kept `low`) | `$1.083536` |
| **M2.8** | `Oracle` (`golden_retrieval`) & `H2` (`qwen_embeddings`) | `dev` (`20`) | `7/20` (`35.0%`) / `2/20` (`10.0%`) | `N/A` / `62.23%` | `0` `≥100k` turns; `20/20` recovered | `$0.271757` / `$0.453232` |
| **M3** | **Frozen `H0` vs. `H2` (`4` trials, `src/agent_core/` frozen)** | `held_out` (`120`/arm) | **`12.50%` → `17.50%`** | `65.73%` → **`68.29%`** | `26/5` → **`0/0`**; **`126/126` (`100%`)** | `$5.274780`\* → **`$3.829694`** |

## Measured Dev Results (`20` `dev` Tasks)

- **M1 Baseline vs. Diagnostic Oracle (`max_turns=20`):** Unchanged `B0 (bm25)` scored `1 / 20` (`5.0%` `pass^1`, `33.62%` mean required-doc recall, `13 / 20` max-turn hits), while `Oracle (golden_retrieval)` scored `4 / 20` (`20.0%`). See [docs/m1_baseline_and_diagnostic.md](docs/m1_baseline_and_diagnostic.md).
- **M2 Isolated Ablations & Selection (`max_turns=20`):**
  - **`B1` (Tool Protocol & Recovery Guard, `bm25`):** `0 / 20` (`0.0%`) — prompt grounding regressed `task_034` despite `3 / 3` clean Python guard recoveries (pruned).
  - **`B2` (Search-Loop Breaker, `bm25`):** **`3 / 20` (`15.0%`)** `pass^1`, `41.93%` recall, `9 / 20` max-turn hits, `$0.231156` actual billed cost (`80.17%` cache hit rate) (kept).
  - **`B3` (`bm25_grep` Retrieval, B0 harness):** `2 / 20` (`10.0%`) `pass^1`, **`44.37%`** macro recall, `$0.299865` actual billed cost (kept).
  - **`B4` (`B2 + B3`, `bm25_grep`):** `1 / 20` (`5.0%`) `pass^1`, `43.05%` recall, `$0.278918` actual billed cost.
  - See [docs/m2_ablation_report.md](docs/m2_ablation_report.md) for per-task flip analysis, false-block/cap-retry inspection, and `max_turns=20` findings.
- **M2.5 Turn-Budget Calibration & Refined Candidate (`max_turns=40`, `orchestrator_max_steps=200`, `bm25`):**
  - **`B0_40` (Baseline, `40` turns):** `1 / 20` (`5.0%`) `pass^1`, `39.33%` macro recall, `1 / 20` max-turn hits, `4 / 2` direct/un-unlocked tool errors, `15,043,349` tokens, `$0.520926` actual billed cost (`84.50%` cache hit rate).
  - **`B5` (Refined: Python-only `B1` guards + backoff `B2` search breaker, prompt grounding OFF):** `1 / 20` (`5.0%`) `pass^1`, `40.95%` macro recall, `1 / 20` max-turn hits, **`0 / 0`** direct/un-unlocked tool errors (`36` triggers, `32` recovered, `0` false blocks), `13,252,768` tokens (`-11.9%`), **`$0.431932`** actual billed cost (`-17.1%` vs. `B0_40`).
  - See [docs/m25_refinement_report.md](docs/m25_refinement_report.md) for `B0 (20t)` vs. `B0_40 (40t)` vs. `B5 (40t)` metrics and the M3 `B5` freeze recommendation.
- **M2.6 Model Upgrade (`Claude Haiku 5.5`, `reasoning_effort="low"`, OpenRouter `cache_control`) + Ungrounded-Timestamp Guard (`bm25`, `max_turns=40`, `orchestrator_max_steps=200`):**
  - **`H0` (Haiku Baseline, all guardrails OFF):** **`3 / 20` (`15.0%`)** `pass^1`, `54.99%` macro recall, `0 / 20` max-turn hits, `1 / 1` direct/un-unlocked tool errors, `13,234,283` tokens, `90.84%` cache hit rate, `$0.565327` actual billed cost.
  - **`H1` (Haiku B5+: `B1` Python-only guards + backoff `B2` search breaker + `ungrounded_timestamp_guard`):** `2 / 20` (`10.0%`) `pass^1`, `48.68%` macro recall, `0 / 20` max-turn hits, **`0 / 0`** direct/un-unlocked tool errors (`22 / 22` guard triggers recovered, `0` false blocks), `14,358,013` tokens, **`92.08%`** cache hit rate, **`$0.521636`** actual billed cost (`-7.7%` vs. `H0`).
  - See [docs/m26_haiku_upgrade_report.md](docs/m26_haiku_upgrade_report.md) for precheck calibration, `B0_40`/`B5`/`H0`/`H1` comparison, `H0` vs. `H1` flips, and the M3 `H1` freeze recommendation.
- **M2.7 Single-Variable Reasoning Effort Check (`H1 medium` vs. `H1 low`, `bm25`, `max_turns=40`, `orchestrator_max_steps=200`):**
  - **`H1 (medium)`:** `3 / 20` (`15.0%`) `pass^1` (tying `H0 (low)` with `0 / 4` multi-step near-miss closures), `66.99%` macro recall, `1 / 20` max-turn hits (`task_088`), `0 / 0` direct/un-unlocked tool errors (`13` triggers, `12` recovered, `0` false blocks), `23,382,207` tokens, `93.15%` cache hit rate, `5` tasks (`53` turns) `≥100k` long-context warnings, `$1.083536` actual billed cost (`2.08×` `H1 (low)`'s `$0.521636`). Confirmed freezing `reasoning_effort="low"` (`H1` + `H0`) for M3.
  - See [docs/m27_reasoning_effort_check.md](docs/m27_reasoning_effort_check.md) for the `H0 (low)` vs. `H1 (low)` vs. `H1 (medium)` table, per-task flip breakdown, and M3 freeze rationale.
- **M2.8 Haiku Retrieval Ceiling & OpenRouter Dense/Hybrid Retrieval Check (`reasoning_effort="low"`, `max_turns=40`, `orchestrator_max_steps=200`):**
  - **`Oracle (golden_retrieval, diagnostic)`:** **`7 / 20` (`35.0%`)** `pass^1` (`5` pure retrieval-blocked tasks vs. `H1 bm25`, `$0.271757` billed), clearing the `>= 6 / 20` GO gate for dense retrieval testing.
  - **`H2 (qwen_embeddings, guarded)`:** `2 / 20` (`10.0%`) `pass^1`, **`62.23%`** macro recall (`+13.55 pp` over `H1`), `0 / 20` max-turn hits, `20 / 20` guard recoveries (`0` false blocks), **`0`** `≥100k` long-context warnings, and **`$0.453232`** actual billed LLM cost (`-13.1%` vs. `H1`; plus `$0.002237` one-time 698-doc OpenRouter embedding cache).
  - **`H3 (qwen_embeddings_grep, guarded)`:** `1 / 20` (`5.0%`) `pass^1`, `54.04%` macro recall, `2` tasks (`12` turns) `≥100k` warnings, `$0.532163` billed. Recommended freezing **`H2` (`qwen_embeddings`)** head-to-head against `H0` (`bm25` control) for M3 (`held_out` × `4` trials).
  - See [docs/m28_retrieval_hypothesis_report.md](docs/m28_retrieval_hypothesis_report.md) for the Oracle 2×2 matrix, 5-arm comparison table, per-task flip breakdown, and M3 budget projection (`~$6.11`).

## Quickstart

### 1. Setup
```bash
uv sync
./scripts/setup_tau2_data.sh
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
```

### 2. Offline Quality Checks
```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run pytest -v
```

### 3. Run Evaluations & Offline Diagnostics
```bash
# Verify OpenRouter models without spending tokens
uv run python -m eval_harness.runner --config configs/m26_dev_h1_haiku_b5plus.json --check-models-only

# Run a 20-task dev evaluation (supports --resume-dir to resume interrupted runs)
uv run python -m eval_harness.runner --config configs/m26_dev_h1_haiku_b5plus.json --run-id m26_dev_h1_haiku_b5plus

# Analyze traces offline (with required_documents recall across KB_search and grep)
uv run python -m eval_harness.diagnostics \
  --run-dir artifacts/runs/m26_dev_h1_haiku_b5plus \
  --tasks-dir vendor/tau2-bench/data/tau2/domains/banking_knowledge/tasks \
  --splits-file configs/task_splits.json
```

## Documentation
- [docs/core/roadmap.md](docs/core/roadmap.md) — Program goals, architecture rules, and milestone status.
- [docs/core/milestone.md](docs/core/milestone.md) — Active/completed milestone feature contracts and acceptance criteria.
- [docs/core/architecture.md](docs/core/architecture.md) — Module boundaries (`src/agent_core/` vs. `src/eval_harness/`) and component details.
- [docs/m0_benchmark_audit.md](docs/m0_benchmark_audit.md) — `tau2-bench` `v1.0.1` domain inventory, grading rules, and split firewall.
- [docs/m1_baseline_and_diagnostic.md](docs/m1_baseline_and_diagnostic.md) — M1 user-simulator calibration, B0 vs. Oracle metrics, and failure taxonomy.
- [docs/m2_ablation_report.md](docs/m2_ablation_report.md) — M2 isolated ablations (`B1`–`B3`), pruning rationale, and `B4` evaluation.
- [docs/m25_refinement_report.md](docs/m25_refinement_report.md) — M2.5 40-turn calibration (`B0_40`), `B5` refinement evaluation, and M3 freeze recommendation.
- [docs/m26_haiku_upgrade_report.md](docs/m26_haiku_upgrade_report.md) — M2.6 `Claude Haiku 5.5` upgrade, caching/thinking calibration, `ungrounded_timestamp_guard`, and `H0` vs. `H1` `dev` comparison.
- [docs/m27_reasoning_effort_check.md](docs/m27_reasoning_effort_check.md) — M2.7 single-variable reasoning-effort check (`H1 low` vs. `H1 medium`) and M3 `low` freeze decision.
- [docs/m28_retrieval_hypothesis_report.md](docs/m28_retrieval_hypothesis_report.md) — M2.8 Haiku `golden_retrieval` ceiling check, `qwen_embeddings` (`H2`) vs. `qwen_embeddings_grep` (`H3`) `dev` evaluation, and M3 `H2` freeze recommendation.
- [docs/m3_held_out_evaluation.md](docs/m3_held_out_evaluation.md) — M3 frozen held-out portfolio case study (`H0` vs. `H2`, `30` tasks × `4` trials = `240` simulations), `pass^1`..`pass^4`, Wilson CIs, 30-task paired grid, and `M0 → M3` verdict.
