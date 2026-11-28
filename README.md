# banking-agent-reliability-lab

`banking-agent-reliability-lab` is a reproducible evaluation workbench for testing and improving a policy-aware banking customer support agent. It runs simulated customer conversations against Sierra Research's `tau2-bench` benchmark (`banking_knowledge` domain, pinned to `v1.0.1`), enforces strict USD spend ceilings and a protected held-out test split, and produces per-task traces and offline failure diagnostics so reliability fixes are driven by measured evidence.

## How It Works

```mermaid
flowchart LR
    CFG["configs/*.json"] --> RUN["eval_harness/runner.py"]
    RUN --> ADP["eval_harness/tau2_adapter.py"]
    ADP --> CORE["agent_core/ (Baseline Agent)"]
    ADP --> TAU["tau2-bench v1.0.1"]
    RUN --> ART["artifacts/runs/"]
    ART --> DIAG["eval_harness/diagnostics.py"]
```

## Example Diagnostic Result (Milestone 1, `20` `dev` Tasks)

Comparing the unchanged baseline agent with Best-Match 25 keyword search (`bm25`) against the benchmark's upper-bound `golden_retrieval` diagnostic (`role: "diagnostic_oracle"`, which places each task's ground-truth policy documents directly in the prompt) reveals where failures actually come from:

- **Baseline B0 (`bm25`):** `1 / 20` passed (`5.0%`), `33.62%` mean required-document recall, `13 / 20` tasks hit the `20`-turn limit (`$0.448542` USD).
- **Oracle Diagnostic (`golden_retrieval`):** `4 / 20` passed (`20.0%`, `$0.339412` USD).
- **Takeaway:** `3` tasks failed purely due to missing retrieval (`task_005`, `task_017`, `task_098`), while `16` tasks failed even with golden documents inlined—driven by discoverable-tool protocol errors (`10 / 20` tasks in Oracle called internal tools directly without unlocking), repetitive search loops (`5 / 19` B0 failures), and skipped prerequisite checks.

See [docs/m1_baseline_and_diagnostic.md](docs/m1_baseline_and_diagnostic.md) for the full failure taxonomy and M2 ablation plan.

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
uv run python -m eval_harness.runner --config configs/m1_dev_b0_bm25.json --check-models-only

# Run the 20-task dev baseline (supports --resume-dir to resume interrupted runs)
uv run python -m eval_harness.runner --config configs/m1_dev_b0_bm25.json --run-id m1_dev_b0_bm25

# Analyze traces and compare against the diagnostic oracle offline
uv run python -m eval_harness.diagnostics \
  --run-dir artifacts/runs/m1_dev_b0_bm25 \
  --compare-oracle-dir artifacts/runs/m1_dev_oracle_golden \
  --tasks-dir vendor/tau2-bench/data/tau2/domains/banking_knowledge/tasks \
  --splits-file configs/task_splits.json
```

## Documentation
- [docs/core/roadmap.md](docs/core/roadmap.md) — Program goals, architecture rules, and milestone status.
- [docs/core/milestone.md](docs/core/milestone.md) — Active/completed milestone feature contracts and acceptance criteria.
- [docs/core/architecture.md](docs/core/architecture.md) — Module boundaries (`src/agent_core/` vs. `src/eval_harness/`) and component details.
- [docs/m0_benchmark_audit.md](docs/m0_benchmark_audit.md) — `tau2-bench` `v1.0.1` domain inventory, grading rules, and split firewall.
- [docs/m1_baseline_and_diagnostic.md](docs/m1_baseline_and_diagnostic.md) — M1 user-simulator calibration, B0 vs. Oracle metrics, and failure taxonomy.
