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

## Measured Dev Results (`20` `dev` Tasks, `max_turns=20`)

- **M1 Baseline vs. Diagnostic Oracle:** Unchanged `B0 (bm25)` scored `1 / 20` (`5.0%` `pass^1`, `33.62%` mean required-doc recall, `13 / 20` max-turn hits), while `Oracle (golden_retrieval)` scored `4 / 20` (`20.0%`). See [docs/m1_baseline_and_diagnostic.md](docs/m1_baseline_and_diagnostic.md).
- **M2 Isolated Ablations & Selection:**
  - **`B1` (Tool Protocol & Recovery Guard, `bm25`):** `0 / 20` (`0.0%`) — prompt grounding regressed `task_034` despite `3 / 3` clean Python guard recoveries (pruned).
  - **`B2` (Search-Loop Breaker, `bm25`):** **`3 / 20` (`15.0%`)** `pass^1`, `41.93%` recall, `9 / 20` max-turn hits, `$0.231156` actual billed cost (`80.17%` cache hit rate) (kept).
  - **`B3` (`bm25_grep` Retrieval, B0 harness):** `2 / 20` (`10.0%`) `pass^1`, **`44.37%`** macro recall, `$0.299865` actual billed cost (kept).
  - **`B4` (`B2 + B3`, `bm25_grep`):** `1 / 20` (`5.0%`) `pass^1`, `43.05%` recall, `$0.278918` actual billed cost.
  - See [docs/m2_ablation_report.md](docs/m2_ablation_report.md) for per-task flip analysis, false-block/cap-retry inspection, and `max_turns=20` findings.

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
uv run python -m eval_harness.runner --config configs/m2_dev_b2_search_breaker.json --check-models-only

# Run a 20-task dev ablation (supports --resume-dir to resume interrupted runs)
uv run python -m eval_harness.runner --config configs/m2_dev_b2_search_breaker.json --run-id m2_dev_b2_search_breaker

# Analyze traces offline (with required_documents recall across KB_search and grep)
uv run python -m eval_harness.diagnostics \
  --run-dir artifacts/runs/m2_dev_b2_search_breaker \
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
