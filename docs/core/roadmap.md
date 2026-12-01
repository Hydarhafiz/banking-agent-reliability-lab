# Roadmap — `banking-agent-reliability-lab`

## Program Goal
Build, diagnose, and harden a policy-aware banking customer support agent evaluated on Sierra Research's `tau2-bench` (`banking_knowledge` domain, pinned to `v1.0.1`).

## Architecture Principles
- **Strict Separation of Concerns:** `src/agent_core/` holds pure agent reasoning, conversation state, and LLM client abstractions with zero imports from `tau2` or `src/eval_harness/`.
- **Reproducible Benchmarking:** Pin `tau2-bench` to `v1.0.1`, preserve upstream behavior without silent patches, and enforce a deterministic `dev` / `held_out` task firewall.
- **Budget & Turn Safety:** Pin exact OpenRouter model slugs (never `openrouter/auto`), enforce USD spend ceilings and turn limits, and log full structured run manifests and traces.

## Milestones

| Milestone | Scope | Status | Summary |
| --- | --- | --- | --- |
| **M0: Benchmark Feasibility, Project Skeleton & Smoke Test** | Python 3.12 + `uv`, pinned `tau2-bench` `v1.0.1` (`knowledge` extra, `bm25`), domain audit, deterministic splits (`dev=20`, `held_out=30`, `smoke=5`), minimal `BaselineBankingAgent` + `HalfDuplexAgent` adapter, budget guard, offline `pytest` suite, and 5-task OpenRouter smoke run. | `done` | Completed: `tau2 v1.0.1` (`fc0055dc`, `97` tasks / `698` docs), `14/14` offline `pytest` pass, `5/5` smoke tasks executed (`1/5` pass, `2,394,813` tokens, `$0.100678` USD). |
| **M1: Simulator Speed Calibration, Clean Dev Baseline (B0), Oracle Diagnostic & Failure Taxonomy** | User simulator calibration (`user_llm_args` + `gpt-4.1-mini`), `NL_ASSERTION` split audit, resumable runner, offline diagnostics (`diagnostics.py`), 20-task `dev` `B0 (bm25)` vs. `Oracle (golden_retrieval)` comparison, and per-task failure taxonomy. | `done` | Completed: `18/18` offline `pytest` pass; `gpt-4.1-mini` calibration cut user tokens `97.5%–97.8%` & latency `47.5%–74.7%`; `B0 (bm25)` `1/20` (`5.0%`, `33.62%` recall, `$0.448542`) vs. `Oracle` `4/20` (`20.0%`, `$0.339412`); total M1 spend `$0.859707`; top M2 targets: tool-protocol/precondition guards, search-loop breaker, and hybrid retrieval. |
| **M2: Guardrails & Reliability** | Cached OpenRouter cost accounting, modular domain-agnostic guardrails (`B1` tool protocol & recovery, `B2` search-loop breaker), `bm25_grep` retrieval (`B3`), and evidence-based `B4` combination on `20` `dev` tasks. | `done` | Completed: `25/25` offline `pytest` pass; `B1` `0/20` (`$0.244300`, pruned due to prompt regression on `task_034`), `B2` `3/20` (`15.0%`, `9/20` max-turns, `$0.231156`, kept), `B3` `2/20` (`10.0%`, `44.37%` recall, `$0.299865`, kept), `B4` (`B2+B3`) `1/20` (`5.0%`, `43.05%` recall, `$0.278918`); total M2 spend `$1.054239` (`$1.666334` uncached). |
| **M2.5: Turn-Budget Calibration & Candidate B5 Refinement** | Separate `orchestrator_max_steps` (`200`) from `max_turns` (`40`), refine `consecutive_search_cap` with active non-search tool hints and soft backoff, evaluate `B0_40` vs. `B5` (`bm25` + `B1` Python-only guards + refined `B2` search breaker) on `20` `dev` tasks, and recommend freeze candidate for M3. | `done` | Completed: `29/29` offline `pytest` pass; `B0_40` `1/20` (`5.0%`, `39.33%` recall, `1/20` max-turns, `4/2` tool errors, `15.04M` tokens, `$0.520926`) vs. `B5` `1/20` (`5.0%`, `40.95%` recall, `1/20` max-turns, `0/0` tool errors, `36/32` triggers/recoveries, `0` false blocks, `13.25M` tokens, `$0.431932`); total M2.5 spend `$0.952858` (`$1.315103` uncached); recommended `B5` freeze over `B0_40`. |
| **M3: Serving & Operationalization** | FastAPI wrapper and operational packaging if needed (deferred). | `planned` | Deferred past M2.5. |
