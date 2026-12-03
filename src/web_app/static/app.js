(function () {
  "use strict";

  const THEME_STORAGE_KEY = "bal_theme";

  const state = {
    activeTab: "overview",
    manifest: null,
    activeScenarioId: null,
    activeScenarioDetail: null,
    keyMomentsOnly: true,
    scrubberStep: null,
    sandboxScenarios: [],
    sandboxEnabled: false,
    sandboxMaxTurns: 24,
    sandboxMaxCostUsd: "0.25",
    sandboxRateLimitPerHour: 20,
    sandboxSessionId: null,
    sandboxSuggestedPrompt: "",
    sandboxProgressivePrompts: [],
  };

  function el(tag, className, textContent) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (textContent !== undefined && textContent !== null) {
      node.textContent = String(textContent);
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function getSavedTheme() {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY);
      if (saved === "dark" || saved === "light") return saved;
    } catch (_err) {
      // Ignore storage access failures in restricted environments.
    }
    return "light";
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = resolved;
    const toggle = document.getElementById("theme-toggle");
    if (toggle) {
      const isDark = resolved === "dark";
      toggle.setAttribute("aria-pressed", String(isDark));
      toggle.setAttribute(
        "aria-label",
        isDark ? "Switch to light theme" : "Switch to dark theme"
      );
      toggle.textContent = isDark ? "Light mode" : "Dark mode";
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, resolved);
    } catch (_err) {
      // Ignore storage access failures.
    }
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    const tabs = ["overview", "replays", "sandbox"];
    tabs.forEach((name) => {
      const btn = document.getElementById("tab-btn-" + name);
      const panel = document.getElementById("tab-" + name);
      const isCurrent = name === tabName;
      btn.classList.toggle("active", isCurrent);
      panel.hidden = !isCurrent;
    });
  }

  async function loadHealth() {
    const pill = document.getElementById("health-pill");
    try {
      const resp = await fetch("/health");
      const data = await resp.json();
      pill.textContent =
        "Frozen core · " + data.replay_scenarios_loaded + " replays ready";
    } catch (_err) {
      pill.textContent = "Status unavailable";
    }
  }

  async function loadReplays() {
    const container = document.getElementById("replay-scenario-list");
    try {
      const resp = await fetch("/api/replays");
      const manifest = await resp.json();
      state.manifest = manifest;
      renderScenarioCards(manifest.scenarios || []);
      if (manifest.scenarios && manifest.scenarios.length > 0) {
        await selectReplayScenario(manifest.scenarios[0].scenario_id);
      }
    } catch (_err) {
      clear(container);
      container.appendChild(el("div", "loading-box", "Failed to load replay scenarios."));
    }
  }

  function tagClass(tag) {
    const lower = (tag || "").toLowerCase();
    if (lower.includes("trade-off")) return "tag-pill tag-tradeoff";
    if (lower.includes("guardrail") || lower.includes("loop")) return "tag-pill tag-guardrail";
    return "tag-pill";
  }

  function renderScenarioCards(scenarios) {
    const container = document.getElementById("replay-scenario-list");
    clear(container);
    scenarios.forEach((sc) => {
      const card = el("button", "scenario-card");
      card.type = "button";
      card.dataset.scenarioId = sc.scenario_id;
      if (sc.scenario_id === state.activeScenarioId) {
        card.classList.add("active");
      }

      const top = el("div", "scenario-card-top");
      top.appendChild(el("span", tagClass(sc.tag), sc.tag));
      top.appendChild(
        el("span", "scenario-task-meta", sc.task_id + " · Trial " + sc.trial_idx)
      );
      card.appendChild(top);
      card.appendChild(el("h3", "", sc.title));
      card.appendChild(
        el(
          "div",
          "scenario-card-scores",
          "Standard AI: " +
            sc.h0_passes_of_4 +
            "/4 passed → Upgraded AI: " +
            sc.h2_passes_of_4 +
            "/4 passed"
        )
      );
      card.addEventListener("click", () => selectReplayScenario(sc.scenario_id));
      container.appendChild(card);
    });
  }

  async function selectReplayScenario(scenarioId) {
    state.activeScenarioId = scenarioId;
    state.scrubberStep = null;
    document.querySelectorAll(".scenario-card").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.scenarioId === scenarioId);
    });

    const resp = await fetch("/api/replays/" + encodeURIComponent(scenarioId));
    if (!resp.ok) return;
    state.activeScenarioDetail = await resp.json();
    renderScenarioDetail();
  }

  function formatSafetyChecksMetric(arm) {
    if (!arm.guardrails_enabled) {
      return "Off";
    }
    if (arm.guard_triggers_count === 0) {
      return "0 needed";
    }
    return arm.guard_triggers_recovered + "/" + arm.guard_triggers_count + " fixed";
  }

  function renderArmMetrics(containerId, arm) {
    const box = document.getElementById(containerId);
    clear(box);
    const items = [
      ["Outcome", arm.passed ? "PASS" : "FAIL"],
      [
        "Policies Found",
        arm.doc_recall_pct !== null ? arm.doc_recall_pct + "%" : "N/A",
      ],
      ["Safety Checks", formatSafetyChecksMetric(arm)],
      ["Turns", String(arm.agent_turns)],
      ["Time", arm.latency_s + "s"],
      ["Cost", "$" + Number(arm.actual_billed_cost_usd).toFixed(4)],
    ];
    items.forEach(([label, val]) => {
      const cell = el("div", "metric-cell");
      cell.appendChild(el("div", "m-label", label));
      cell.appendChild(el("div", "m-val", val));
      box.appendChild(cell);
    });
  }

  function renderGuardStrip(containerId, arm) {
    const strip = document.getElementById(containerId);
    clear(strip);
    const triggers = arm.guard_triggers || [];
    if (!arm.guardrails_enabled) {
      strip.textContent = "Safety Guardrails OFF (unguarded baseline)";
      return;
    }
    if (triggers.length === 0) {
      strip.textContent = "Safety Guardrails ON · No invalid tool calls needed blocking";
      return;
    }
    const counts = {};
    triggers.forEach((g) => {
      counts[g.guard_type] = (counts[g.guard_type] || 0) + 1;
    });
    const summary = Object.entries(counts)
      .map(([k, v]) => v + "× " + k)
      .join(", ");
    strip.textContent =
      "Caught & Fixed (" +
      arm.guard_triggers_recovered +
      "/" +
      triggers.length +
      "): " +
      summary;
  }

  function findGuardInsertIndex(guard, turns) {
    const target = (guard.detail || "").trim();
    if (guard.guard_type === "un_unlocked_discoverable_tool") {
      const idx = turns.findIndex(
        (t) =>
          t.role === "assistant" &&
          (t.tool_calls || []).some(
            (tc) =>
              tc.name === "unlock_discoverable_agent_tool" &&
              tc.arguments &&
              tc.arguments.agent_tool_name === target
          )
      );
      if (idx >= 0) return idx;
    }
    if (guard.guard_type === "ungrounded_timestamp") {
      const idx = turns.findIndex(
        (t) =>
          t.role === "assistant" &&
          (t.tool_calls || []).some((tc) => tc.name === "get_current_time")
      );
      if (idx >= 0) return idx;
    }
    if (guard.guard_type === "consecutive_search_cap") {
      let searchTurns = 0;
      for (let i = 0; i < turns.length; i++) {
        const t = turns[i];
        if (
          t.role === "assistant" &&
          (t.tool_calls || []).some((tc) => tc.name === "KB_search" || tc.name === "grep")
        ) {
          searchTurns += 1;
          if (searchTurns >= 4) return i + 1;
        }
      }
    }
    return Math.min(turns.length, Math.max(0, guard.turn - 1));
  }

  function isKeyMomentTurn(turn) {
    if (turn.role === "user") return true;
    if (turn.role === "assistant") return true;
    if (turn.role === "tool") {
      const isError = (turn.content || "").trim().startsWith("Error:");
      const isSearch =
        turn.tool_name === "KB_search" ||
        turn.tool_name === "grep" ||
        (turn.retrieved_doc_ids && turn.retrieved_doc_ids.length > 0);
      return isError || isSearch;
    }
    return false;
  }

  function buildTimelineEntries(arm, keyMomentsOnly) {
    const turns = arm.turns || [];
    const guards = arm.guard_triggers || [];
    const guardsByIndex = new Map();
    guards.forEach((g) => {
      const idx = findGuardInsertIndex(g, turns);
      if (!guardsByIndex.has(idx)) guardsByIndex.set(idx, []);
      guardsByIndex.get(idx).push(g);
    });

    const entries = [];
    for (let i = 0; i < turns.length; i++) {
      if (guardsByIndex.has(i)) {
        guardsByIndex.get(i).forEach((g) => entries.push({ kind: "guard", guard: g }));
      }
      if (!keyMomentsOnly || isKeyMomentTurn(turns[i])) {
        entries.push({ kind: "turn", turn: turns[i] });
      }
    }
    if (guardsByIndex.has(turns.length)) {
      guardsByIndex.get(turns.length).forEach((g) => entries.push({ kind: "guard", guard: g }));
    }
    return entries;
  }

  function friendlyRoleLabel(turn) {
    if (turn.role === "user") return "Customer";
    if (turn.role === "assistant") {
      return turn.tool_calls && turn.tool_calls.length > 0
        ? "AI Action"
        : "AI Reply";
    }
    if (turn.role === "tool") {
      return turn.tool_name ? "Tool Result · " + turn.tool_name : "Tool Result";
    }
    return turn.role;
  }

  function renderTimeline(containerId, entries, maxEntries) {
    const box = document.getElementById(containerId);
    clear(box);
    const limit = maxEntries === null ? entries.length : Math.min(maxEntries, entries.length);

    for (let i = 0; i < limit; i++) {
      const item = entries[i];
      if (item.kind === "guard") {
        const g = item.guard;
        const card = el("div", "guard-card");
        const status = g.recovered ? "Caught & Fixed in-turn ✓" : "Blocked (unrecovered)";
        card.appendChild(
          el("div", "guard-card-title", "Guardrail Caught & Fixed · " + g.guard_type)
        );
        card.appendChild(
          el(
            "div",
            "",
            "Tool: " + g.tool_name + " · Detail: " + (g.detail || "blocked") + " · " + status
          )
        );
        box.appendChild(card);
        continue;
      }

      const t = item.turn;
      const card = el("div", "turn-card role-" + t.role);
      const head = el("div", "turn-head");
      head.appendChild(el("span", "", friendlyRoleLabel(t)));
      head.appendChild(el("span", "", "step " + t.step_idx));
      card.appendChild(head);

      if (t.tool_calls && t.tool_calls.length > 0) {
        const tcList = el("div", "tool-badge-list");
        t.tool_calls.forEach((tc) => {
          const argPreview = Object.entries(tc.arguments || {})
            .map(([k, v]) => k + "=" + JSON.stringify(v))
            .join(", ");
          tcList.appendChild(
            el("span", "tool-badge", tc.name + "(" + argPreview.slice(0, 100) + ")")
          );
        });
        card.appendChild(tcList);
      }

      if (t.role === "tool") {
        const hasRetrievedDocs =
          Array.isArray(t.retrieved_doc_ids) && t.retrieved_doc_ids.length > 0;
        if (hasRetrievedDocs) {
          card.appendChild(
            el(
              "div",
              "turn-body",
              "Searched banking policies → " +
                t.retrieved_doc_ids.length +
                " matching documents returned"
            )
          );
          const details = document.createElement("details");
          details.className = "doc-collapse";
          details.appendChild(
            el(
              "summary",
              "",
              "Found " + t.retrieved_doc_ids.length + " policy document(s) — Show IDs"
            )
          );
          const docList = el("div", "tool-badge-list");
          t.retrieved_doc_ids.forEach((docId) => {
            docList.appendChild(el("span", "doc-badge", docId));
          });
          details.appendChild(docList);
          card.appendChild(details);
        } else if (t.tool_summary) {
          card.appendChild(el("div", "turn-body", t.tool_summary));
        }
        if (t.content && (!state.keyMomentsOnly || t.content.trim().startsWith("Error:"))) {
          const rawDetails = document.createElement("details");
          rawDetails.className = "raw-tool-collapse";
          rawDetails.appendChild(el("summary", "", "Show raw tool output"));
          rawDetails.appendChild(el("div", "turn-body", t.content));
          card.appendChild(rawDetails);
        }
      } else if (t.content) {
        card.appendChild(el("div", "turn-body", t.content));
      }

      box.appendChild(card);
    }
  }

  function renderScenarioDetail() {
    const detail = state.activeScenarioDetail;
    if (!detail) return;
    document.getElementById("replay-detail").hidden = false;

    const manifestScenario = (
      (state.manifest && state.manifest.scenarios) ||
      []
    ).find((s) => s.scenario_id === detail.scenario_id);

    const tagEl = document.getElementById("detail-tag");
    tagEl.className = tagClass(detail.tag);
    tagEl.textContent = detail.tag + " · " + detail.task_id + " (Trial " + detail.trial_idx + ")";
    document.getElementById("detail-title").textContent =
      (manifestScenario && manifestScenario.title) || detail.title;

    const goalText =
      detail.customer_goal || (manifestScenario && manifestScenario.customer_goal) || "";
    const goalWrap = document.getElementById("detail-goal-wrap");
    const goalSpan = document.getElementById("detail-customer-goal");
    if (goalWrap && goalSpan) {
      goalSpan.textContent = goalText;
      goalWrap.hidden = !goalText;
    }

    document.getElementById("detail-summary").textContent = detail.summary;

    const h0 = detail.arms.h0;
    const h2 = detail.arms.h2;

    const h0Badge = document.getElementById("h0-badge");
    h0Badge.textContent = h0.passed ? "PASS" : "FAIL";
    h0Badge.className = "outcome-badge " + (h0.passed ? "pass" : "fail");

    const h2Badge = document.getElementById("h2-badge");
    h2Badge.textContent = h2.passed ? "PASS" : "FAIL";
    h2Badge.className = "outcome-badge " + (h2.passed ? "pass" : "fail");

    renderArmMetrics("h0-metrics", h0);
    renderArmMetrics("h2-metrics", h2);
    renderGuardStrip("h0-guards", h0);
    renderGuardStrip("h2-guards", h2);

    const h0Entries = buildTimelineEntries(h0, state.keyMomentsOnly);
    const h2Entries = buildTimelineEntries(h2, state.keyMomentsOnly);
    const maxTotal = Math.max(h0Entries.length, h2Entries.length);

    if (state.scrubberStep !== null) {
      state.scrubberStep = Math.max(1, Math.min(state.scrubberStep, maxTotal));
    }
    const modeLabel = state.keyMomentsOnly ? "Key Moments" : "All Steps";
    const statusText =
      state.scrubberStep === null
        ? modeLabel + " (" + maxTotal + ")"
        : "Step " + state.scrubberStep + " / " + maxTotal;
    document.getElementById("scrubber-status").textContent = statusText;

    renderTimeline("h0-timeline", h0Entries, state.scrubberStep);
    renderTimeline("h2-timeline", h2Entries, state.scrubberStep);
  }

  /* Safe DOM-only Markdown renderer (zero innerHTML / zero XSS risk) */
  function appendInlineMarkdown(parent, text) {
    const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      } else {
        parent.appendChild(document.createTextNode(token));
      }
      lastIndex = pattern.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function appendSafeMarkdown(container, rawText) {
    const text = String(rawText || "").replace(/\r\n/g, "\n");
    const lines = text.split("\n");
    let currentList = null;
    let paragraphLines = [];

    function flushParagraph() {
      if (paragraphLines.length === 0) return;
      const p = document.createElement("p");
      paragraphLines.forEach((line, idx) => {
        if (idx > 0) p.appendChild(document.createElement("br"));
        appendInlineMarkdown(p, line);
      });
      container.appendChild(p);
      paragraphLines = [];
    }

    function flushList() {
      if (currentList) {
        container.appendChild(currentList);
        currentList = null;
      }
    }

    lines.forEach((rawLine) => {
      const trimmed = rawLine.trim();
      const bulletMatch = rawLine.match(/^\s*[-*]\s+(.*)$/);
      if (bulletMatch) {
        flushParagraph();
        if (!currentList) currentList = document.createElement("ul");
        const li = document.createElement("li");
        appendInlineMarkdown(li, bulletMatch[1]);
        currentList.appendChild(li);
      } else if (trimmed === "") {
        flushParagraph();
        flushList();
      } else {
        flushList();
        paragraphLines.push(rawLine);
      }
    });

    flushParagraph();
    flushList();
  }

  function resetTelemetryIdle() {
    document.getElementById("tel-turns").textContent = "0 / " + state.sandboxMaxTurns;
    document.getElementById("tel-cost").textContent =
      "$0.000000 / $" + state.sandboxMaxCostUsd;
    document.getElementById("tel-status").textContent = "Not started";

    const dbBox = document.getElementById("tel-db");
    clear(dbBox);
    dbBox.appendChild(
      el("div", "tel-empty", "Start a session to view customer & account status.")
    );

    const guardBox = document.getElementById("tel-guards");
    clear(guardBox);
    guardBox.appendChild(el("div", "tel-empty", "No safety intercepts triggered yet."));

    const toolBox = document.getElementById("tel-tools");
    clear(toolBox);
    toolBox.appendChild(el("div", "tel-empty", "No tool calls executed yet."));

    document.getElementById("tel-raw-json").textContent = "No active session.";
  }

  function renderProgressivePromptButtons(prompts, isSessionActive) {
    const row = document.getElementById("sandbox-progressive-prompts");
    clear(row);
    if (!Array.isArray(prompts) || prompts.length === 0) {
      row.hidden = true;
      return;
    }
    row.hidden = false;
    row.appendChild(el("span", "progressive-label", "Guided Multi-Turn Prompts:"));
    prompts.forEach((promptText, idx) => {
      const btn = el("button", "prompt-step-btn", "Turn " + (idx + 1) + " Prompt");
      btn.type = "button";
      btn.disabled = !isSessionActive;
      btn.title = promptText;
      btn.addEventListener("click", () => {
        const input = document.getElementById("sandbox-message-input");
        input.value = promptText;
        input.focus();
      });
      row.appendChild(btn);
    });
  }

  async function loadSandboxMetadata() {
    const resp = await fetch("/api/sandbox/scenarios");
    const data = await resp.json();
    state.sandboxEnabled = Boolean(data.sandbox_enabled);
    state.sandboxScenarios = data.scenarios || [];
    state.sandboxMaxTurns = Number(data.max_turns || 24);
    state.sandboxMaxCostUsd = String(data.max_session_cost_usd || "0.25");
    state.sandboxRateLimitPerHour = Number(data.rate_limit_per_hour || 20);

    const notice = document.getElementById("sandbox-notice");
    if (notice) {
      clear(notice);
      const strong = el("strong", "", "Passcode-Protected Live Execution:");
      notice.appendChild(strong);
      notice.appendChild(
        document.createTextNode(
          " Runs the frozen src/agent_core/ agent (Upgraded H2 Python guardrails ON) over OpenRouter against resettable synthetic banking scenarios. Protected by a " +
            state.sandboxRateLimitPerHour +
            " req/hr IP rate limit, " +
            state.sandboxMaxTurns +
            "-turn cap, and $" +
            state.sandboxMaxCostUsd +
            "/session cost limit."
        )
      );
    }

    const disabledBanner = document.getElementById("sandbox-disabled-banner");
    if (!state.sandboxEnabled) {
      disabledBanner.hidden = false;
      disabledBanner.textContent = data.sandbox_disabled_reason || "Live Sandbox is disabled.";
    } else {
      disabledBanner.hidden = true;
    }

    const select = document.getElementById("sandbox-scenario");
    clear(select);
    state.sandboxScenarios.forEach((sc) => {
      const opt = document.createElement("option");
      opt.value = sc.scenario_id;
      opt.textContent = sc.title;
      select.appendChild(opt);
    });
    updateScenarioHint();
    resetTelemetryIdle();
  }

  function updateScenarioHint() {
    const select = document.getElementById("sandbox-scenario");
    const sc = state.sandboxScenarios.find((item) => item.scenario_id === select.value);
    const hint = document.getElementById("sandbox-scenario-hint");
    const expected = document.getElementById("sandbox-expected-outcome");
    if (sc) {
      state.sandboxSuggestedPrompt = sc.suggested_prompt || "";
      state.sandboxProgressivePrompts = sc.progressive_prompts || [];
      hint.textContent = sc.subtitle;
      expected.textContent = sc.policy_outcome;
      renderProgressivePromptButtons(
        state.sandboxProgressivePrompts,
        Boolean(state.sandboxSessionId)
      );
    }
  }

  function handleScenarioDropdownChange() {
    // Prevent sending turns for a newly selected scenario into a prior session's mock DB.
    state.sandboxSessionId = null;
    setSandboxInteractive(false);
    showSandboxError("");
    updateScenarioHint();
    resetTelemetryIdle();

    const select = document.getElementById("sandbox-scenario");
    const selected = state.sandboxScenarios.find((item) => item.scenario_id === select.value);
    const scenarioName = selected ? selected.title : "selected scenario";
    const chatWin = document.getElementById("sandbox-chat-window");
    clear(chatWin);
    const promptBox = el("div", "empty-chat");
    promptBox.appendChild(document.createTextNode("Click "));
    promptBox.appendChild(el("strong", "", "Start Session"));
    promptBox.appendChild(document.createTextNode(" to begin " + scenarioName + "."));
    chatWin.appendChild(promptBox);
  }

  function showSandboxError(msg) {
    const box = document.getElementById("sandbox-error");
    if (!msg) {
      box.hidden = true;
      box.textContent = "";
    } else {
      box.hidden = false;
      box.textContent = msg;
    }
  }

  function renderReadableDbState(dbSummary) {
    const box = document.getElementById("tel-db");
    clear(box);
    if (!dbSummary) {
      box.appendChild(el("div", "tel-empty", "No active session."));
      return;
    }

    (dbSummary.users || []).forEach((u) => {
      const row = el("div", "tel-row");
      row.appendChild(el("span", "", "Customer: " + u.name));
      row.appendChild(
        el(
          "span",
          "tel-pill " + (u.verified ? "ok" : "neutral"),
          u.verified ? "Verified: Yes" : "Verified: No"
        )
      );
      box.appendChild(row);
    });

    (dbSummary.cards || []).forEach((c) => {
      const row = el("div", "tel-row");
      row.appendChild(el("span", "", c.card_name));
      let label = c.fee_waived ? "Fee Waived: Yes" : "Status: " + (c.status || "active");
      let pillClass = c.fee_waived || c.status === "locked" ? "ok" : "neutral";
      if (c.replacement_ordered) {
        label += " · Replaced";
        pillClass = "ok";
      }
      row.appendChild(el("span", "tel-pill " + pillClass, label));
      box.appendChild(row);
    });

    if (typeof dbSummary.disputes_count === "number" && dbSummary.disputes_count > 0) {
      const dRow = el("div", "tel-row");
      dRow.appendChild(el("span", "", "Unauthorized Disputes Filed"));
      dRow.appendChild(el("span", "tel-pill ok", String(dbSummary.disputes_count)));
      box.appendChild(dRow);
    }

    if (
      typeof dbSummary.provisional_credits_total_usd === "number" &&
      dbSummary.provisional_credits_total_usd > 0
    ) {
      const cRow = el("div", "tel-row");
      cRow.appendChild(el("span", "", "Provisional Credit Applied"));
      cRow.appendChild(
        el("span", "tel-pill ok", "$" + dbSummary.provisional_credits_total_usd.toFixed(2))
      );
      box.appendChild(cRow);
    }

    const escRow = el("div", "tel-row");
    escRow.appendChild(el("span", "", "Human Escalations Logged"));
    const escCount = dbSummary.escalations_count || 0;
    escRow.appendChild(
      el("span", "tel-pill " + (escCount > 0 ? "ok" : "neutral"), String(escCount))
    );
    box.appendChild(escRow);
  }

  function renderReadableGuards(guards) {
    const box = document.getElementById("tel-guards");
    clear(box);
    if (!guards || guards.length === 0) {
      box.appendChild(el("div", "tel-empty", "No safety intercepts triggered yet."));
      return;
    }
    guards.forEach((g) => {
      const item = el("div", "tel-guard-item");
      const head = el("div", "tel-tool-head");
      head.appendChild(el("strong", "", g.guard_type));
      head.appendChild(
        el(
          "span",
          "tel-pill " + (g.recovered ? "ok" : "warn"),
          g.recovered ? "Fixed ✓" : "Blocked"
        )
      );
      item.appendChild(head);
      item.appendChild(
        el("div", "tel-tool-summary", g.tool_name + (g.detail ? " · " + g.detail : ""))
      );
      box.appendChild(item);
    });
  }

  function renderReadableToolCalls(toolCalls) {
    const box = document.getElementById("tel-tools");
    clear(box);
    if (!toolCalls || toolCalls.length === 0) {
      box.appendChild(el("div", "tel-empty", "No tool calls executed yet."));
      return;
    }
    toolCalls.forEach((tc) => {
      const item = el("div", "tel-tool-item");
      const head = el("div", "tel-tool-head");
      head.appendChild(el("strong", "", tc.name));
      head.appendChild(
        el("span", "tel-pill " + (tc.is_error ? "err" : "ok"), tc.is_error ? "Error" : "OK")
      );
      item.appendChild(head);
      if (tc.summary) {
        item.appendChild(el("div", "tel-tool-summary", tc.summary));
      }
      box.appendChild(item);
    });
  }

  function renderSandboxState(snapshot) {
    document.getElementById("tel-turns").textContent =
      snapshot.turns_used + " / " + snapshot.max_turns;
    document.getElementById("tel-cost").textContent =
      "$" + snapshot.cost_usd + " / $" + snapshot.max_cost_usd;
    document.getElementById("tel-status").textContent =
      snapshot.stopped_reason || "active";

    renderReadableDbState(snapshot.db_summary);
    renderReadableGuards(snapshot.all_guard_triggers || []);
    renderReadableToolCalls(snapshot.turn_tool_calls || []);

    document.getElementById("tel-raw-json").textContent = JSON.stringify(
      {
        db_summary: snapshot.db_summary,
        all_guard_triggers: snapshot.all_guard_triggers,
        turn_tool_calls: snapshot.turn_tool_calls || [],
      },
      null,
      2
    );

    const chatWin = document.getElementById("sandbox-chat-window");
    clear(chatWin);
    const msgs = snapshot.messages || [];
    if (msgs.length === 0) {
      chatWin.appendChild(
        el("div", "empty-chat", "Session ready. Send a message or click Use Sample Prompt.")
      );
    } else {
      msgs.forEach((m) => {
        const bubble = el("div", "chat-msg " + m.role);
        appendSafeMarkdown(bubble, m.content);
        chatWin.appendChild(bubble);
      });
      chatWin.scrollTop = chatWin.scrollHeight;
    }
  }

  function setSandboxInteractive(active) {
    document.getElementById("btn-reset-session").disabled = !active;
    document.getElementById("sandbox-message-input").disabled = !active;
    document.getElementById("btn-fill-prompt").disabled = !active;
    document.getElementById("btn-send-message").disabled = !active;
    renderProgressivePromptButtons(state.sandboxProgressivePrompts, active);
  }

  async function startSandboxSession() {
    showSandboxError("");
    const passcode = document.getElementById("sandbox-passcode").value;
    const scenarioId = document.getElementById("sandbox-scenario").value;
    const resp = await fetch("/api/sandbox/sessions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Sandbox-Passcode": passcode,
      },
      body: JSON.stringify({ scenario_id: scenarioId }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showSandboxError(data.detail || "Failed to start sandbox session.");
      return;
    }
    state.sandboxSessionId = data.session_id;
    state.sandboxSuggestedPrompt = data.suggested_prompt || "";
    state.sandboxProgressivePrompts = data.progressive_prompts || [];
    setSandboxInteractive(true);
    renderSandboxState(data);
  }

  async function sendSandboxMessage(event) {
    event.preventDefault();
    if (!state.sandboxSessionId) return;
    showSandboxError("");
    const input = document.getElementById("sandbox-message-input");
    const message = input.value.trim();
    if (!message) return;

    const sendBtn = document.getElementById("btn-send-message");
    sendBtn.disabled = true;
    try {
      const passcode = document.getElementById("sandbox-passcode").value;
      const resp = await fetch(
        "/api/sandbox/sessions/" + encodeURIComponent(state.sandboxSessionId) + "/messages",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Sandbox-Passcode": passcode,
          },
          body: JSON.stringify({ message }),
        }
      );
      const data = await resp.json();
      if (!resp.ok) {
        showSandboxError(data.detail || "Failed to execute sandbox turn.");
        return;
      }
      input.value = "";
      renderSandboxState(data);
    } finally {
      sendBtn.disabled = !state.sandboxSessionId;
    }
  }

  async function resetSandboxSession() {
    if (!state.sandboxSessionId) return;
    showSandboxError("");
    const passcode = document.getElementById("sandbox-passcode").value;
    const resp = await fetch(
      "/api/sandbox/sessions/" + encodeURIComponent(state.sandboxSessionId) + "/reset",
      {
        method: "POST",
        headers: {
          "X-Sandbox-Passcode": passcode,
        },
      }
    );
    const data = await resp.json();
    if (!resp.ok) {
      showSandboxError(data.detail || "Failed to reset sandbox session.");
      return;
    }
    renderSandboxState(data);
  }

  function wireEvents() {
    const themeToggle = document.getElementById("theme-toggle");
    if (themeToggle) {
      themeToggle.addEventListener("click", () => {
        const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
        applyTheme(current === "dark" ? "light" : "dark");
      });
    }

    document.getElementById("tab-btn-overview").addEventListener("click", () => switchTab("overview"));
    document.getElementById("tab-btn-replays").addEventListener("click", () => switchTab("replays"));
    document.getElementById("tab-btn-sandbox").addEventListener("click", () => switchTab("sandbox"));
    document.getElementById("btn-cta-replays").addEventListener("click", () => switchTab("replays"));
    document.getElementById("btn-cta-sandbox").addEventListener("click", () => switchTab("sandbox"));

    document.getElementById("btn-mode-key").addEventListener("click", () => {
      state.keyMomentsOnly = true;
      state.scrubberStep = null;
      document.getElementById("btn-mode-key").classList.add("active");
      document.getElementById("btn-mode-all").classList.remove("active");
      renderScenarioDetail();
    });

    document.getElementById("btn-mode-all").addEventListener("click", () => {
      state.keyMomentsOnly = false;
      state.scrubberStep = null;
      document.getElementById("btn-mode-all").classList.add("active");
      document.getElementById("btn-mode-key").classList.remove("active");
      renderScenarioDetail();
    });

    document.getElementById("btn-prev-turn").addEventListener("click", () => {
      if (!state.activeScenarioDetail) return;
      state.scrubberStep = state.scrubberStep === null ? 1 : Math.max(1, state.scrubberStep - 1);
      renderScenarioDetail();
    });

    document.getElementById("btn-next-turn").addEventListener("click", () => {
      if (!state.activeScenarioDetail) return;
      state.scrubberStep = state.scrubberStep === null ? 1 : state.scrubberStep + 1;
      renderScenarioDetail();
    });

    document.getElementById("btn-show-all").addEventListener("click", () => {
      state.scrubberStep = null;
      renderScenarioDetail();
    });

    document
      .getElementById("sandbox-scenario")
      .addEventListener("change", handleScenarioDropdownChange);
    document.getElementById("btn-start-session").addEventListener("click", startSandboxSession);
    document.getElementById("btn-reset-session").addEventListener("click", resetSandboxSession);
    document.getElementById("sandbox-chat-form").addEventListener("submit", sendSandboxMessage);
    document.getElementById("btn-fill-prompt").addEventListener("click", () => {
      const input = document.getElementById("sandbox-message-input");
      input.value = state.sandboxSuggestedPrompt;
      input.focus();
    });
  }

  applyTheme(getSavedTheme());
  wireEvents();
  loadHealth();
  loadReplays();
  loadSandboxMetadata();
})();
