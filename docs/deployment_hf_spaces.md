# Deploying to Hugging Face Spaces (Docker SDK, Free CPU Basic Tier)

This guide explains how to deploy the **Banking Agent Reliability Lab** web app (`src/web_app/`) to a free **Hugging Face Space** (`CPU Basic · 2 vCPU · 16 GB RAM · $0/month`) using the repository's slim non-root `Dockerfile`.

## Why This Packaging Works at $0/Month

- **No `tau2-bench` or raw `artifacts/` in the image:** `Dockerfile` runs `uv sync --frozen --no-default-groups --no-install-project`, installing only `fastapi`, `uvicorn`, `litellm`, `python-dotenv`, `pydantic`, and `httpx` alongside `src/agent_core/`, `src/web_app/`, and the compact `data/demo_traces/` bundle (`~532 KB`).
- **Zero API cost for public visitors:** The **Public Trace Replay** tab reads exclusively from `data/demo_traces/`.
- **Graceful degraded mode if secrets are unset:** Without Space Secrets configured, `GET /`, `GET /health`, and `GET /api/replays*` still return `200 OK`, while Live Sandbox endpoints return `503` with a clear disabled message.

---

## Step 1 — Create the Hugging Face Space

1. Sign in to [huggingface.co/spaces](https://huggingface.co/spaces) and click **New Space**.
2. Configure:
   - **Space name:** `banking-agent-reliability-lab`
   - **License:** `mit` (or your preferred license)
   - **Select the Space SDK:** **Docker** (choose **Blank**)
   - **Space hardware:** **CPU basic · Free**
   - **Visibility:** Public
3. Create the Space.

## Step 2 — Configure Space Secrets (Optional for Live Sandbox)

In your Space **Settings → Variables and secrets → Repository secrets**, add:

- `OPENROUTER_API_KEY` — Your OpenRouter API key (used only by the passcode-gated Live Sandbox).
- `SANDBOX_ACCESS_CODE` — A private operator passcode you choose (compared server-side with `hmac.compare_digest` against the `X-Sandbox-Passcode` header).

> [!TIP]
> You can skip Step 2 if you only want the Public Trace Replay portfolio demo online—it costs `$0` in API fees.

## Step 3 — Required Hugging Face Space `README.md` YAML Header

Hugging Face Spaces requires a YAML frontmatter block at the top of the **Space repository's** `README.md` (with `app_port: 7860`). When pushing to your HF Space remote (or mirroring via GitHub Actions), include this exact header on the Space `README.md`:

```yaml
---
title: Banking Agent Reliability Lab
emoji: 🏦
colorFrom: slate
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---
```

> [!NOTE]
> Keep your GitHub repository's `README.md` clean without HF Space YAML frontmatter unless you sync directly from GitHub to HF. If deploying from a clean Space clone or automated sync branch, prepend the YAML block above to the Space's `README.md`.

## Step 4 — Push to Hugging Face Spaces

```bash
# 1. Clone your new HF Space into a separate directory (or add as a remote)
git clone https://huggingface.co/spaces/<your-hf-username>/banking-agent-reliability-lab hf-space

# 2. Copy the deployable repo files (excluding .env, artifacts/, vendor/, .venv/)
rsync -av --exclude='.git' --exclude='.env' --exclude='.venv' --exclude='artifacts' \
  --exclude='vendor' --exclude='.sdd' --exclude='data/.embeddings_cache' \
  /path/to/banking-agent-reliability-lab/ hf-space/

# 3. Prepend the Step 3 YAML header to hf-space/README.md, then commit & push
cd hf-space
git add .
git commit -m "Deploy Banking Agent Reliability Lab (Docker SDK, port 7860)"
git push
```

## Step 5 — Verify Deployment

Once the Space status changes to **Running**:

1. Open your Space URL (e.g., `https://<your-hf-username>-banking-agent-reliability-lab.hf.space`).
2. Check `/health` returns `{"status": "ok", "replay_scenarios_loaded": 5, ...}`.
3. Switch through the 5 scenarios in **Public Trace Replay** and scrub turns (`Prev Turn` / `Next Turn`).
4. If you configured `OPENROUTER_API_KEY` and `SANDBOX_ACCESS_CODE`, open **Live Sandbox**, enter your passcode, start a session, and verify real `agent_core` guardrail telemetry.
