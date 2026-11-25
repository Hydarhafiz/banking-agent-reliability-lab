# banking-agent-reliability-lab

A clean, reproducible evaluation lab for building and diagnosing policy-aware banking customer support agents on Sierra Research's `tau2-bench` (`banking_knowledge` domain, pinned to `v1.0.1`).

## Repository Layout
- `src/agent_core/` — Pure agent state, message/tool contracts, `BaselineBankingAgent`, and `LiteLLMClient` (zero benchmark imports).
- `src/eval_harness/` — `tau2` `HalfDuplexAgent` adapter, deterministic split firewall, `Decimal` budget guard, OpenRouter model verifier, JSON manifest/trace writer, and CLI runner.
- `configs/` — Deterministic task splits (`task_splits.json`) and run settings (`m0_smoke.json`).
- `docs/` — Architecture, SDD milestone specs, benchmark audit (`m0_benchmark_audit.md`), and smoke report (`m0_smoke_report.md`).
- `tests/` — Offline `pytest` unit and contract suite (no live LLM calls).
- `artifacts/` — Gitignored run logs/manifests (`artifacts/runs/`), plus sanitized samples in `artifacts/samples/`.

## Setup
```bash
uv sync
./scripts/setup_tau2_data.sh
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY
```

## Offline Verification
```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run pytest -v
```

## M0 Smoke Run
```bash
uv run python -m eval_harness.runner --config configs/m0_smoke.json --check-models-only
uv run python -m eval_harness.runner --config configs/m0_smoke.json
```
