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
| **M1: Simulator Speed Calibration, Clean Dev Baseline (B0), Oracle Diagnostic & Failure Taxonomy** | User simulator `user_llm_args` calibration (`reasoning_effort="low"`), `NL_ASSERTION` split audit, resumable runner, offline trace/recall analyzer (`diagnostics.py`), 20-task `dev` `B0 (bm25)` vs. `Oracle (golden_retrieval)` comparison, and per-task failure taxonomy. | `in_progress` | Active: planning & evaluation plumbing. |
| **M2: Guardrails & Reliability** | Policy compliance checks, deterministic tool-use validation, and targeted reliability improvements driven by M1 failure taxonomy (deferred). | `planned` | Deferred past M1. |
| **M3: Serving & Operationalization** | FastAPI wrapper and operational packaging if needed (deferred). | `planned` | Deferred past M1. |
