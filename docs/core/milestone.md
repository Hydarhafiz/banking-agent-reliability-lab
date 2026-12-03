# Active Milestone — `milestone-4`

**Title:** FastAPI Public Trace Replay, Passcode-Locked Live Sandbox, CI & Hugging Face Spaces Docker Packaging  
**Status:** `done`  
**Admitted Quality Commands:**
- `uv run ruff format --check src tests`
- `uv run ruff check src tests`
- `uv run pytest -v`

## Strict M4 Architectural & Safety Rules
1. **Keep `src/agent_core/` Frozen & Pure:** Do NOT edit any file inside `src/agent_core/`. Reuse `BaselineBankingAgent`, `LiteLLMClient`, and `AgentFeatureConfig` directly inside the Live Sandbox. Extend `tests/test_architecture_boundary.py` so both `src/agent_core/` and `src/web_app/` have zero `tau2` or `eval_harness` imports.
2. **Zero Runtime API Cost for Public Visitors:** The Public Trace Replay tab serves exclusively from committed sanitized JSON files under `data/demo_traces/`—never calling OpenRouter.
3. **Strict Secret & Budget Safety on Live Sandbox:**
   - Never hardcode `OPENROUTER_API_KEY` or `SANDBOX_ACCESS_CODE` in code or frontend JS.
   - Verify `X-Sandbox-Passcode` server-side using `hmac.compare_digest`. Return `503` with a clear disabled message on sandbox endpoints when `SANDBOX_ACCESS_CODE` or `OPENROUTER_API_KEY` is unset, while keeping Trace Replay and `/health` 100% functional.
   - Enforce per-IP sliding-window rate limiting (`20` sandbox requests/hour) and hard per-session caps (`max_turns=12`, `max_session_cost_usd=0.10`, in-memory session TTL cleanup).
4. **Offline Verification Only:** All M4 `pytest` tests verify routes, tool execution, guardrail recovery, passcode auth, disabled `503`, rate limits, and `$0.10` cost caps using mocked LLM clients with zero live OpenRouter calls.

---

## Feature Contracts

### `M4-1`: Curated Sanitized M3 Trace Replay Bundle & Exporter
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Implemented `scripts/export_demo_traces.py` and exported 5 sanitized paired M3 `held_out` trace bundles (`task_015`, `task_089`, `task_064`, `task_080`, `task_007`) plus `data/demo_traces/manifest.json` (`532 KB` total) with verified M3 headline KPIs, action completion %, doc recall %, guardrail triggers/recoveries, latency, and billed cost; added `tests/test_demo_traces.py` verifying schema completeness and zero leaked paths/secrets (`44/44` `pytest` pass, `ruff` clean).
- **Scope:**
  - Create `scripts/export_demo_traces.py` reading local `artifacts/runs/m3_held_out_h0_baseline` and `artifacts/runs/m3_held_out_h2_dense_guarded` traces plus `vendor/tau2-bench` task definitions (`required_documents`) to produce `data/demo_traces/manifest.json` and per-scenario paired trace JSONs.
  - Add offline `pytest` coverage (`tests/test_demo_traces.py`) validating manifest KPIs, schema completeness, absence of leaked local paths/secrets, and compact payload bounds.
- **Non-Goals:** No changes to `src/agent_core/` or `src/eval_harness/`; no live API calls.
- **Acceptance Criteria:** `M4-1-01` (5 paired M3 scenarios exported with verified `H0` vs `H2` metrics and KPIs), `M4-1-02` (zero local paths, env vars, or oversized raw blobs in `data/demo_traces/`), `M4-1-03` (`ruff` and `pytest -v` green).
- **Durable Evidence:** `scripts/export_demo_traces.py`, `data/demo_traces/*.json`, `tests/test_demo_traces.py`, `docs/core/milestone.md`.

### `M4-2`: FastAPI Backend, Passcode-Locked Live Sandbox & Built-In Web UI
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Split `tau2[knowledge]` into `eval` dependency group in `pyproject.toml`/`uv.lock` while keeping `uv sync` default groups complete; built modular `src/web_app/` (`config.py`, `security.py`, `replay_store.py`, `sandbox_env.py`, `sandbox_manager.py`, `main.py`) + responsive single-page HTML/CSS/JS UI (`src/web_app/static/`) with Public Trace Replay ($0 cost) and Passcode-Locked Live Sandbox reusing frozen `BaselineBankingAgent` (`H2` Python-only guardrails ON) with `hmac.compare_digest` auth, `503` disabled state, 20 req/hr IP rate limit, `max_turns=12`, `$0.10` session cost cap, and TTL cleanup; extended `tests/test_architecture_boundary.py` for `src/web_app/` and added offline `tests/test_web_app.py` (`50/50` `pytest` pass, `ruff` clean).
- **Scope:**
  - Split `tau2[knowledge]` into `eval` dependency group in `pyproject.toml` (kept in `default-groups` for dev/CI, excluded via `--no-default-groups` in Docker) and declare `fastapi` + `uvicorn` in core `[project.dependencies]`; update `uv.lock` offline.
  - Build `src/web_app/` (`config.py`, `replay_store.py`, `security.py`, `sandbox_env.py`, `sandbox_manager.py`, `main.py`) implementing `GET /`, `GET /health`, `GET /api/replays`, `GET /api/replays/{scenario_id}`, `GET /api/sandbox/scenarios`, `POST /api/sandbox/sessions`, `POST /api/sandbox/sessions/{session_id}/messages`, and `POST /api/sandbox/sessions/{session_id}/reset`.
  - Build `src/web_app/static/` (`index.html`, `styles.css`, `app.js`) with M3 KPI header strip, disclaimer, Public Trace Replay tab (scenario cards, side-by-side `H0` vs `H2` metrics, interactive turn-by-turn scrubber with `KB_search` / tool / guardrail recovery cards), and Passcode-Locked Live Sandbox tab with telemetry panel.
  - Extend `tests/test_architecture_boundary.py` to enforce zero `tau2` or `eval_harness` imports in `src/web_app/` and add comprehensive offline `tests/test_web_app.py`.
- **Non-Goals:** Zero edits to `src/agent_core/`; no React/Node build pipeline; no live OpenRouter calls in tests.
- **Acceptance Criteria:** `M4-2-01` (`GET /` and `GET /health` + replay APIs work at $0 API cost), `M4-2-02` (sandbox enforces `503` when secrets unset, `401` via `hmac.compare_digest` on bad/missing passcode, `429` per-IP sliding-window limit, `max_turns=12`, `$0.10` session cost cap, TTL cleanup, and clean reset), `M4-2-03` (mocked LLM end-to-end sandbox turn shows real `agent_core` guardrail interception & recovery), `M4-2-04` (`test_architecture_boundary.py`, `ruff`, and `pytest -v` green).
- **Durable Evidence:** `pyproject.toml`, `uv.lock`, `src/web_app/**`, `tests/test_architecture_boundary.py`, `tests/test_web_app.py`, `docs/core/milestone.md`.

### `M4-3`: Docker, Hugging Face Spaces Packaging & GitHub Actions CI
- **Type:** `build`
- **Status:** `done`
- **Route:** `["builder-executor", "tdd-loop"]`
- **Outcome:** Added slim non-root `Dockerfile` (`uid 1000`, `PORT=7860`, `--no-default-groups` excluding `tau2-bench`), `.dockerignore`, `docker-compose.yml`, `.env.example` placeholder for `SANDBOX_ACCESS_CODE`, `.github/workflows/ci.yml`, `docs/deployment_hf_spaces.md`, and `tests/test_packaging_and_ci.py`; verified slim runtime install (`56` packages, zero `tau2`), local FastAPI server startup (`200 OK` on `/`, `/health`, `/api/replays`, `/api/replays/task_015`, `/api/sandbox/scenarios`), `ruff`, and `52/52` `pytest` pass (Docker CLI not installed in local host environment).
- **Scope:**
  - Add `Dockerfile`, `.dockerignore`, and `docker-compose.yml` installing only core `agent_core` + `web_app` runtime dependencies as UID `1000` non-root user listening on `${PORT:-7860}`.
  - Add `.github/workflows/ci.yml` running `uv sync`, `uv run ruff format --check src tests`, `uv run ruff check src tests`, and `uv run pytest -v` on push/PR to `main`.
  - Write `docs/deployment_hf_spaces.md` with exact HF Space metadata (`sdk: docker`, `app_port: 7860`), secret setup (`OPENROUTER_API_KEY`, `SANDBOX_ACCESS_CODE`), and push/sync checklist.
  - Run local FastAPI server smoke verification (`GET /health`, `GET /api/replays`) and check Docker build if Docker daemon is available.
- **Non-Goals:** No live HF Space deployment or secret pushing without user authorization.
- **Acceptance Criteria:** `M4-3-01` (Docker files exclude `tau2-bench`/`artifacts/`, run as UID 1000 on port 7860), `M4-3-02` (CI workflow matches admitted quality gates), `M4-3-03` (local FastAPI server verified `200 OK` on `/health` and `/api/replays`; `ruff` and `pytest -v` green).
- **Durable Evidence:** `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.github/workflows/ci.yml`, `docs/deployment_hf_spaces.md`, `docs/core/milestone.md`.

### `M4-4`: Milestone 4 Closure & Canonical Reconciliation
- **Type:** `documentation-release`
- **Status:** `done`
- **Route:** `["release-manager-sync"]`
- **Outcome:** Reconciled `README.md`, `docs/core/architecture.md`, `docs/core/roadmap.md`, and `docs/core/milestone.md` with verified M4 behavior and updated GitHub-native Mermaid diagram; confirmed `src/agent_core/` tree SHA unchanged (`d5a87ac4123ca7dabf73c2069d636ea63145ff92`); purged `.sdd/active/milestone-4/`; verified `ruff format --check src tests`, `ruff check src tests`, and `52/52` offline `pytest -v` pass.
- **Scope:** Update `README.md` and `docs/core/{architecture,roadmap,milestone}.md` per Documentation Clarity Standard; sweep tests/artifacts; create final documentation-release commit.
- **Acceptance Criteria:** `M4-4-01` (canonical docs converged, ephemeral state purged, `ruff` and `pytest -v` green, `src/agent_core/` git tree SHA unchanged).
- **Durable Evidence:** `README.md`, `docs/core/{architecture,roadmap,milestone}.md`.
