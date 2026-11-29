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
| **M2: Guardrails & Reliability** | Cached OpenRouter cost accounting, modular domain-agnostic guardrails (`B1` tool protocol & recovery, `B2` search-loop breaker), `bm25_grep` retrieval (`B3`), and evidence-based `B4` combination on `20` `dev` tasks. | `in_progress` | Active milestone: isolated `dev` ablations (`B1`–`B3`) and evidence-based `B4` selection targeting `B0` (`1/20 = 5.0%`) failure modes. |
| **M3: Serving & Operationalization** | FastAPI wrapper and operational packaging if needed (deferred). | `planned` | Deferred past M2. |
