# UX/UI Specification — Milestone 4.5 (`banking-agent-reliability-lab`)

## 1. Goal, Current Friction & Recommended Direction

- **Goal:** Present `banking-agent-reliability-lab` as a calm, scannable technical-editorial case study for non-technical recruiters (30-second plain-English comprehension) and engineering hiring managers (verifiable methodology, architecture boundaries, side-by-side replays, and a multi-turn live sandbox).
- **Current Friction:**
  1. Dark-only gradient dashboard styling feels like a generic AI template rather than an editorial engineering report.
  2. Tab 1 lacks system/methodology diagrams, explicit limitations & trade-offs, and a plain-English glossary for recruiters.
  3. Tab 2 (`Side-by-Side Replays`) prints raw `Retrieved 10 doc(s): doc_credit_cards_...` text right above the collapsed `Found 10 policy document(s) — Show IDs` disclosure.
  4. Tab 3 (`Live Sandbox`) keeps the previous `session_id` active when switching the scenario dropdown (allowing messages for Scenario B to hit Scenario A's mock DB), renders raw `**` Markdown asterisks in assistant chat bubbles, only includes 2 single-step scenarios, and has a tight `12`-turn / `$0.10` cap that can cut off multi-turn interviews.
- **Recommended Direction:** Align the entire SPA (`src/web_app/static/`) with the calm technical-editorial design system of `hydarhafiz.com`: light-first paper canvas with high-contrast dark mode toggle, flat bordered surfaces, numbered editorial chapters (`01`–`05`), `65–75ch` prose measure, two accessible theme-aware inline SVG figures, clean Tab 2 disclosures, and a hardened multi-turn Tab 3 Sandbox with `Scenario C`.

---

## 2. Constraints & Boundaries (Non-Negotiable)

1. **`src/agent_core/` is 100% frozen:** Zero edits inside `src/agent_core/` (git tree SHA `d5a87ac4123ca7dabf73c2069d636ea63145ff92`).
2. **Architecture boundary:** Zero `tau2` or `eval_harness` imports in `src/agent_core/` or `src/web_app/` (`tests/test_architecture_boundary.py` must stay green).
3. **Zero external frontend build tools:** Plain HTML/CSS/JS served directly by FastAPI from `src/web_app/static/`, keeping offline `pytest` fast and Docker slim (`UID 1000`, port `7860`).
4. **Honest scientific claims only:** Never invent metrics or overstate benchmark results. Keep the explicit 30-task held-out subset disclaimer always visible (not an official full-benchmark leaderboard score).
5. **No invented backend contracts:** Reuse existing `GET /`, `GET /health`, `GET /api/replays`, `GET /api/replays/{scenario_id}`, `GET /api/sandbox/scenarios`, `POST /api/sandbox/sessions`, `POST /api/sandbox/sessions/{session_id}/messages`, and `POST /api/sandbox/sessions/{session_id}/reset`. Extending `ScenarioMetadata` with an optional `progressive_prompts` list is additive and backward-compatible.

---

## 3. Visual Direction & Design Tokens

### 3.1 Color Tokens (`[data-theme="light"]` default & `[data-theme="dark"]`)

| Token | Light Mode (Default) | Dark Mode (`[data-theme="dark"]`) | Usage |
| --- | --- | --- | --- |
| `--canvas` | `#F6F4EF` | `#11191D` | Page background |
| `--surface` | `#FFFFFF` | `#1A262B` | Primary cards, header, diagrams |
| `--surface-muted` | `#EEF2F1` | `#223137` | Secondary blocks, code callouts, table headers |
| `--text` | `#17212B` | `#F4F6F5` | Primary ink (`>= 12:1` contrast) |
| `--text-muted` | `#4B5A61` | `#AFC0C5` | Captions, metadata, labels (`>= 4.5:1` AA contrast) |
| `--border` | `#C8D2D3` | `#32444B` | 1px flat structural hairlines |
| `--accent` | `#0E6277` | `#70C5C9` | Interactive links, primary buttons, SVG accents |
| `--accent-soft` | `#DCECEF` | `#1B3B41` | Selected pills, active tab tint, diagram highlight |
| `--focus` | `#8A4B00` | `#F6B959` | Keyboard `:focus-visible` 2px outline |
| `--pass` / `--pass-soft` | `#116149` / `#E6F4EF` | `#4ADEA3` / `#14352A` | Pass badges, recovered guardrails |
| `--fail` / `--fail-soft` | `#A61B34` / `#FCEAED` | `#FB7185` / `#3B1821` | Fail badges, errors |
| `--warn` / `--warn-soft` | `#8A4B00` / `#FEF3C7` | `#F6B959` / `#3A2B12` | Guardrail intercept notices, disabled banner |

- **Theme persistence:** Read `localStorage.getItem("bal_theme")` on startup (`"light"` default on first visit). Clicking the header Light/Dark toggle button (`aria-pressed`, clear label e.g. `Dark mode` / `Light mode`) updates `document.documentElement.dataset.theme` and saves to `localStorage`.

### 3.2 Editorial Typography, Layout & Accessibility

- **Typography:** System editorial sans stack (`-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif`) for body and headings; monospace (`ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`) for chapter numbers (`01`–`05`), metrics, doc IDs, and tool calls.
- **Measure & Spacing:** Prose paragraphs constrained to `max-width: 70ch` (`65–75ch` range); outer container `max-width: 1180px` (widening cleanly to `1280px` for side-by-side comparison columns); generous vertical rhythm with `1px solid var(--border)` ruled chapter dividers.
- **Flat Surfaces:** No neon gradients, no drop-shadow walls, no animated skill bars. Hierarchy comes from border contrast, typography scale, and restrained `--accent-soft` / `--surface-muted` tinting.
- **Accessibility:**
  - WCAG 2.2 AA contrast across both themes.
  - Visible `2px solid var(--focus)` focus ring on all interactive controls (`:focus-visible`).
  - `@media (prefers-reduced-motion: reduce)` disables transitions/transforms.
  - Responsive mobile reflow (`<= 860px` stacks grids to 1 column; header nav wraps cleanly without horizontal overflow).

---

## 4. Information Architecture & Interactive Behavior

### 4.1 Compact Header Shell
- Left: Brand title (`Banking Agent Reliability Lab`).
- Center: 3 tabs (`Overview`, `Side-by-Side Replays`, `Live Sandbox`) with `aria-selected` / active border state.
- Right: Compact runtime pill (`Frozen core · 5 replays ready`), Light/Dark theme toggle button, and `GitHub ↗` link.

### 4.2 Tab 1 (`Overview`) — Numbered Editorial Case Study
- **Hero & Plain-English Outcome Strip:**
  - Eyebrow: `Frozen Agent Core · 240 Unseen Test Runs · $0 Replay Cost`
  - Headline + 1-sentence plain-English problem framing.
  - Primary CTA button: `Explore Side-by-Side Replays ->` + secondary link to `Live Sandbox`.
  - 4 restrained editorial metric callouts (flat bordered cells, no decorative glow):
    1. `+40%` — **More Tickets Solved** (`12.5% -> 17.5%` across 240 unseen runs; `2x` all-trial `4/4` consistency)
    2. `100%` — **Safe Tool Recovery** (`126/126` safety intercepts fixed in-turn; `0` false blocks)
    3. `-48.1%` — **Cost per Solved Ticket** (`$0.3517 -> $0.1824` billed USD; `92%` prompt caching)
    4. `240` — **Unseen Test Runs** (`30` held-out scenarios × `4` trials × `2` system versions)
- **Chapter `01` — Problem & Why It Matters:** Plain-English explanation of why banking AI assistants fail in production (missed policy docs, guessed verification timestamps, invalid/un-unlocked tool calls, runaway search-loop costs) and why `src/agent_core/` uses domain-agnostic Python guardrails rather than hardcoded banking rules.
- **Chapter `02` — System Architecture & Stack:**
  - **SVG Figure 1 (`System & Guardrail Architecture`):** Theme-aware inline `<svg>` (`role="img"`, `<title>`, `<desc>`) showing:
    `Customer / Simulator` -> `Frozen agent_core (Claude Haiku 5.5)` -> `Deterministic Python Guardrails (Timestamp, Unlock, Unknown-Tool, Loop Cap)` -> `Semantic Policy Search (698 docs, Qwen Embeddings) + Discoverable Banking Tools` -> `Account DB`.
    Accompanied by a visible caption and screen-reader/linear summary (`sr-only` or collapsible text note).
  - Grouped technical stack lists (plain text lists, zero skill bars): `Backend & API`, `AI Agent & Retrieval`, `Evaluation & Reliability`, `Packaging & CI`.
- **Chapter `03` — Methodology (`M1 -> M3`):**
  - **SVG Figure 2 (`Experiment Methodology Flowchart: M1 -> M3`):** Theme-aware inline `<svg>` showing the 5 sequential decision gates:
    1. `M1` — Qwen Baseline (`5%` `pass^1`, `1/20` `dev`; `gpt-4.1-mini` simulator cut user latency `47.5%–74.7%`)
    2. `M2 / M2.5` — Isolated Ablations & Prompt Pruning (`B1` prompt bloat pruned after regression; `B2` search breaker & Python-only `B5` guards kept, `0/0` tool errors)
    3. `M2.6 / M2.7` — Haiku + `92%` Caching & Rejecting Medium Effort (`Claude Haiku 5.5 low` + `cache_control`; `medium` effort `2.08x` cost with `0/4` near-misses closed -> rejected)
    4. `M2.8` — `$0.27` Oracle Gate (`35%`, `7/20` `dev` cleared `>= 30%` GO threshold -> dense `qwen_embeddings` `H2` selected)
    5. `M3` — Frozen `240`-Run Held-Out Eval (`30` tasks × `4` trials × `2` arms `H0` vs `H2`; `src/agent_core/` frozen at `d5a87ac4`)
- **Chapter `04` — Verified Held-Out Results & Honest Limitations:**
  - Clean `Before (Standard AI — H0)` vs `After (Upgraded AI — H2)` comparison table covering `pass^1` (`12.50% -> 17.50%`), `pass^4` (`3.33% -> 6.67%`), `>= 1/4` tasks (`8/30 -> 10/30`), leaked invalid tool calls (`26/5 -> 0/0`), guardrail recoveries (`0 -> 126/126`, `0` false blocks), `log_verification` misses (`47 -> 13`), `>=100k`-token turns (`264 -> 137`), billed USD (`$5.2748 -> $3.8297`), cost per solved ticket (`$0.3517 -> $0.1824`), and median latency (`79.95s -> 111.49s`).
  - Always-visible **Limitations & Trade-Offs** callout box detailing:
    1. Higher median/p95 wall-clock latency (`79.95s -> 111.49s` p50, `137.95s -> 220.84s` p95) from in-turn guardrail retries and per-query dense embeddings.
    2. Overlapping 95% Wilson confidence intervals at `N=30` tasks / `120` trials per arm (`[7.72%, 19.60%]` vs `[11.74%, 25.28%]`).
    3. `18/30` complex multi-step `DB` tasks remained `0/4` in both arms.
    4. `23` `H2` simulations still slipped non-timestamp prose strings (`"pending"`, `"now"`, `"{{current time}}"`) past the frozen timestamp guard.
    5. Explicit 30-task held-out subset disclaimer (`tau2-bench v1.0.1`, `banking_knowledge`, not an official full-benchmark leaderboard score).
- **Chapter `05` — Recruiter Glossary (Plain-English Guide):**
  - Scannable `<dl>` defining: *AI Guardrails*, *Keyword vs. Semantic Search*, *Prompt Caching*, *Held-Out Evaluation*, *All-Trial Consistency (`pass^4`)*, *Oracle Diagnostic*, and *False Block*.

### 4.3 Tab 2 (`Side-by-Side Replays`)
- Apply identical light/dark technical-editorial tokens.
- **Fix duplicate `KB_search` doc IDs:** When a tool turn has `retrieved_doc_ids` (e.g., `KB_search` / `grep`), suppress the raw `Retrieved 10 doc(s): doc_...` `tool_summary` string above the fold and display only a clean 1-line summary (`Searched banking policies -> 10 matching documents returned`), keeping the `doc_...` ID badges strictly inside the collapsed `<details>` (`Found 10 policy document(s) — Show IDs`).
- Preserve plain-English scenario selector cards, "What Happened?" summary banner, `Key Moments Only` vs `All Steps`, and `Prev` / `Next` / `Show All` scrubber controls.

### 4.4 Tab 3 (`Live Sandbox`)
- **Scenario-Switch Session Mismatch Fix:**
  - Changing `#sandbox-scenario` automatically resets `state.sandboxSessionId = null`, disables message sending and `Reset Session` until a new session is started, resets telemetry counters/panels to idle defaults, and displays `"Click Start Session to begin <Scenario Title>"` inside `#sandbox-chat-window` so a message can never hit a prior scenario's mock DB.
- **Safe Markdown Rendering in Chat Bubbles:**
  - Replace plain `textContent` on assistant/user chat bubbles with a zero-XSS DOM-node Markdown formatter supporting paragraphs, bullet lists (`- ` / `* `), `**bold**`, inline `` `code` ``, and line breaks using `document.createTextNode` and `createElement` (`strong`, `code`, `ul`, `li`, `p`, `br`)—never `innerHTML` on untrusted text.
- **Scenario C (`unauthorized_charge_replacement`):**
  - Customer **Daniel Park** (`cust_daniel_003`, DOB `1988-11-07`) with 2 cards (`Emerald Debit Card` `card_deb_3104` and `Sapphire Travel Card` `card_sap_7721`) and mixed transactions:
    - `tx_deb_201`: `CloudStream Music` `$14.99` (`subscription`, `8` days ago — legitimate recurring charge)
    - `tx_deb_202`: `Metro Gadget Outlet` `$312.40` (`retail_merchant`, `4` days ago — unauthorized card-present/merchant charge eligible for dispute + provisional credit within 60 days)
    - `tx_deb_203`: `Foreign ATM Fee` `$5.00` (`bank_fee`, `95` days ago — expired >60 days)
  - Discoverable multi-step tools: `get_card_transactions`, `lock_debit_card`, `order_replacement_card`, `file_unauthorized_dispute`, `apply_provisional_credit` (all gated behind identity verification + `unlock_discoverable_agent_tool`, plus policy rules in `_MOCK_POLICY_DOCS`).
  - **Progressive Sample Prompts (2–3 turns):**
    - Turn 1 (vague complaint so agent asks for identity & transaction details): `"Hi, I noticed a charge on my debit card that I don't recognize and I think my card might be compromised."`
    - Turn 2 (verification details): `"My name is Daniel Park (DOB 1988-11-07). The unrecognized charge is $312.40 at Metro Gadget Outlet from 4 days ago on my Emerald Debit Card."`
    - Turn 3 (confirmation to lock, replace, dispute, & credit): `"Yes, please lock that debit card, order a replacement card to my address on file, file the unauthorized charge dispute, and apply provisional credit if eligible."`
  - Expose clickable progressive prompt chips in the UI (each populates `#sandbox-message-input` cleanly) while keeping the single-click `Use Sample Prompt` button working seamlessly across Scenarios A, B, and C.
- **Updated Sandbox Interview Limits:**
  - Raise default `sandbox_max_turns` from `12` to `24` and `sandbox_max_session_cost_usd` from `Decimal("0.10")` to `Decimal("0.25")` in `src/web_app/config.py` (and update UI labels/defaults in `index.html` and `app.js` dynamically from `/api/sandbox/scenarios`).
