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
uv run python -m eval_harness.runner --config configs/m25_dev_b5_refined.json --check-models-only

# Run a 20-task dev evaluation (supports --resume-dir to resume interrupted runs)
uv run python -m eval_harness.runner --config configs/m25_dev_b5_refined.json --run-id m25_dev_b5_refined

# Analyze traces offline (with required_documents recall across KB_search and grep)
uv run python -m eval_harness.diagnostics \
  --run-dir artifacts/runs/m25_dev_b5_refined \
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
