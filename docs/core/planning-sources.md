# Planning Sources & Authoritative References

| Source | Identity / Pin | Purpose |
| --- | --- | --- |
| `sierra-research/tau2-bench` | Tag `v1.0.1` (`fc0055dc4e0a316c3f83133267fbd6faaa770992`) | Benchmark runtime, `HalfDuplexAgent` interface, `banking_knowledge` tasks (`97`), knowledge docs (`698`), and `bm25` retrieval. |
| `tau2-bench` upstream issues #574 & #599 | Audited against `v1.0.1` in `docs/m0_benchmark_audit.md` | Known `banking_knowledge` read-log allowlist / task-file mismatch findings documented without patching the benchmark. |
| OpenRouter Models API | `https://openrouter.ai/api/v1/models` | Live verification of pinned slugs (`openrouter/qwen/qwen3.7-flash`, `openrouter/anthropic/claude-haiku-5.5`, `openrouter/openai/gpt-4.1-mini`, `openrouter/openai/gpt-5-nano`), tool-calling support, supported parameters, and pricing tiers (including Haiku 5.5's 100k-token long-context override). |
