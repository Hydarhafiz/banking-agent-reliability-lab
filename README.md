# banking-agent-reliability-lab

`banking-agent-reliability-lab` is a reproducible evaluation workbench and interactive FastAPI web showcase for testing and hardening a policy-aware banking customer support agent. It runs simulated customer conversations against Sierra Research's `tau2-bench` (`banking_knowledge` domain, pinned to `v1.0.1`), isolates pure agent logic and deterministic Python guardrails inside `src/agent_core/`, and packages curated held-out trace replays plus a passcode-locked live sandbox for zero-cost portfolio inspection and Hugging Face Spaces Docker deployment.

- **Live Demo (Hugging Face Spaces):** `https://huggingface.co/spaces/<your-hf-username>/banking-agent-reliability-lab` *(placeholder — follow [docs/deployment_hf_spaces.md](docs/deployment_hf_spaces.md) to publish)*

## How It Works

```mermaid
flowchart LR
    CFG["configs/*.json"] --> RUN["eval_harness/runner.py"]
    RUN --> ADP["eval_harness/tau2_adapter.py"]
    ADP --> CORE["agent_core/ (Agent + Guardrails)"]
    ADP --> TAU["tau2-bench v1.0.1"]
    RUN --> ART["artifacts/runs/"]
    ART --> DIAG["eval_harness/diagnostics.py"]
    ART --> EXP["scripts/export_demo_traces.py"]
    EXP --> DEMO["data/demo_traces/"]
    DEMO --> WEB["web_app/ (FastAPI + UI)"]
    CORE --> WEB
```

## Frozen Held-Out Evaluation (`30` `held_out` Tasks × `4` Trials = `240` Simulations)

> [!NOTE]
> These results evaluate a stratified **`30`-task `held_out` subset** of `tau2-bench` `v1.0.1` (`banking_knowledge` domain) with `src/agent_core/` 100% frozen (`d5a87ac4`); they are an internal controlled comparison, not an official full-benchmark leaderboard score.

| Arm | Retrieval & Guardrails | `pass^1` (`120` sims) | `pass^2` / `pass^3` | `pass^4` (`30` tasks) | `>= 1/4` Tasks | Leaked Direct / Un-Unlocked | Guard Recoveries | `>=100k` Turns | Actual Billed USD | Cost / Success |
| --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **`H0`** (Control) | `bm25`, all guardrails OFF | `15/120` (`12.50%`) | `6.11%` / `4.17%` | `1/30` (`3.33%`) | `8/30` (`26.67%`) | `26` / `5` | `0 / 0` | `264` | `$5.274780`\* | `$0.351652` |
| **`H2`** (Candidate) | `qwen_embeddings`, frozen M2.6 Python guards ON | **`21/120` (`17.50%`)** | **`10.00%` / `7.50%`** | **`2/30` (`6.67%`)** | **`10/30` (`33.33%`)** | **`0` / `0`** | **`126 / 126` (`100%`)** | **`137`** | **`$3.829694`** | **`$0.182366`** |

*\*`H0` completed-run manifest billed `$5.274780` (`$5.473458` including `$0.198678` from 2 interrupted attempts before `--resume-dir` after raising the `H0` cap from `$5.00` to `$6.00` with user approval). `H2` completed `120/120` in one pass with `0` errors (`$0.000000` embedding cache hit). See [docs/m3_held_out_evaluation.md](docs/m3_held_out_evaluation.md) for 95% Wilson CIs, `reward_basis` (`DB` vs. `ACTION`) breakdown, latency trade-offs (`79.95s → 111.49s` p50), 30-task paired grid, and known limitations.*

## Full Progression (`M0 → M4`)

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
| **M4** | **FastAPI Trace Replay, Passcode Sandbox, CI & Docker** | Offline + Web | — | — | `5` curated replays; `$0.10` / `12t` initial cap; slim image | `$0.000000` |
| **M4.5** | **Technical-Editorial UI, Diagrams, Glossary & Scenario C** | Offline + Web | — | — | Light/dark SVG case study; `3` scenarios; `$0.25` / `24t` cap | `$0.000000` |

## Quickstart

### 1. Run the FastAPI Trace Replay & Web UI Locally ($0 API Cost)
```bash
# Option A: Direct uvicorn (no OpenRouter key required for Trace Replay)
uv sync
uv run uvicorn web_app.main:app --host 127.0.0.1 --port 7860
# Open http://127.0.0.1:7860

# Option B: Slim Docker container (excludes tau2-bench & artifacts/, port 7860)
docker compose up --build
# Open http://localhost:7860
```
To unlock the **Live Sandbox** tab locally, copy `.env.example` to `.env` and set both `OPENROUTER_API_KEY` and `SANDBOX_ACCESS_CODE`.

### 2. Offline Quality Checks
```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run pytest -v
```

### 3. Run Benchmark Evaluations & Offline Diagnostics
```bash
uv sync
./scripts/setup_tau2_data.sh
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY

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

## Project Structure
- `src/agent_core/` — Frozen pure banking agent & modular Python guardrails (`d5a87ac4`).
- `src/web_app/` — FastAPI backend, passcode-gated Live Sandbox (`max_turns=24`, `$0.25` cap, `20 req/hr`), and static light/dark technical-editorial HTML/CSS/JS UI.
- `src/eval_harness/` — `tau2-bench` adapter, budget guard, split firewall, resumable runner, and diagnostics.
- `data/demo_traces/` — Curated sanitized M3 `H0` vs. `H2` replay bundle (`manifest.json` + 5 paired scenarios).
- `scripts/export_demo_traces.py` — Re-exports sanitized trace bundles from local M3 run artifacts.
- `Dockerfile`, `.dockerignore`, `docker-compose.yml` — Non-root slim container packaging for port `7860`.
- `.github/workflows/ci.yml` — GitHub Actions CI (`ruff format --check`, `ruff check`, `pytest -v`).
- `tests/` — Offline `pytest` suite (`53` tests covering `agent_core`, `eval_harness`, `web_app`, trace bundle, packaging, and architecture boundaries).

## Documentation
- [docs/core/roadmap.md](docs/core/roadmap.md) — Program goals, architecture rules, and milestone status.
- [docs/core/milestone.md](docs/core/milestone.md) — Active/completed milestone feature contracts and acceptance criteria.
- [docs/core/architecture.md](docs/core/architecture.md) — Module boundaries (`src/agent_core/`, `src/web_app/`, `src/eval_harness/`) and component details.
- [docs/deployment_hf_spaces.md](docs/deployment_hf_spaces.md) — Step-by-step Hugging Face Spaces (Docker SDK, CPU Basic, port 7860) deployment guide.
- [docs/m0_benchmark_audit.md](docs/m0_benchmark_audit.md) — `tau2-bench` `v1.0.1` domain inventory, grading rules, and split firewall.
- [docs/m1_baseline_and_diagnostic.md](docs/m1_baseline_and_diagnostic.md) — M1 user-simulator calibration, B0 vs. Oracle metrics, and failure taxonomy.
- [docs/m2_ablation_report.md](docs/m2_ablation_report.md) — M2 isolated ablations (`B1`–`B3`), pruning rationale, and `B4` evaluation.
- [docs/m25_refinement_report.md](docs/m25_refinement_report.md) — M2.5 40-turn calibration (`B0_40`), `B5` refinement evaluation, and M3 freeze recommendation.
- [docs/m26_haiku_upgrade_report.md](docs/m26_haiku_upgrade_report.md) — M2.6 `Claude Haiku 5.5` upgrade, caching/thinking calibration, `ungrounded_timestamp_guard`, and `H0` vs. `H1` `dev` comparison.
- [docs/m27_reasoning_effort_check.md](docs/m27_reasoning_effort_check.md) — M2.7 single-variable reasoning-effort check (`H1 low` vs. `H1 medium`) and M3 `low` freeze decision.
- [docs/m28_retrieval_hypothesis_report.md](docs/m28_retrieval_hypothesis_report.md) — M2.8 Haiku `golden_retrieval` ceiling check, `qwen_embeddings` (`H2`) vs. `qwen_embeddings_grep` (`H3`) `dev` evaluation, and M3 `H2` freeze recommendation.
- [docs/m3_held_out_evaluation.md](docs/m3_held_out_evaluation.md) — M3 frozen held-out portfolio case study (`H0` vs. `H2`, `30` tasks × `4` trials = `240` simulations), `pass^1`..`pass^4`, Wilson CIs, 30-task paired grid, and `M0 → M3` verdict.
