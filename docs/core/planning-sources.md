# Planning Sources & Authoritative References

| Source | Identity / Pin | Purpose |
| --- | --- | --- |
| `sierra-research/tau2-bench` | Tag `v1.0.1` (commit SHA verified in M0-2) | Benchmark runtime, `HalfDuplexAgent` interface, `banking_knowledge` tasks, knowledge docs, and `bm25` retrieval. |
| `tau2-bench` upstream issues #574 & #599 | Audited against `v1.0.1` in `docs/m0_benchmark_audit.md` | Known `banking_knowledge` tool-discovery leakage / task-file mismatch checks documented without patching the benchmark. |
| OpenRouter Models API | `https://openrouter.ai/api/v1/models` | Live verification of pinned slugs (`openrouter/qwen/qwen3.7-flash`, `openrouter/google/gemini-2.5-flash`), tool-calling support, and pricing. |
