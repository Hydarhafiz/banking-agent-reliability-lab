(function () {
  "use strict";

  const state = {
    activeTab: "overview",
    manifest: null,
    activeScenarioId: null,
    activeScenarioDetail: null,
    keyMomentsOnly: true,
    scrubberStep: null, // null = show all in active mode
    sandboxScenarios: [],
    sandboxEnabled: false,
    sandboxSessionId: null,
    sandboxSuggestedPrompt: "",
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
      if (manifest.evaluation_scope && manifest.evaluation_scope.disclaimer) {
        const note = document.getElementById("overview-scope-note");
        if (note) {
          note.textContent =
            "Evaluated on a locked 30-task held-out banking subset (not an official full-benchmark leaderboard submission). Public Trace Replays run at $0 live API cost.";
        }
      }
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
        if (t.tool_summary) {
          card.appendChild(el("div", "turn-body", t.tool_summary));
        }
        if (t.retrieved_doc_ids && t.retrieved_doc_ids.length > 0) {
          const details = document.createElement("details");
          details.className = "doc-collapse";
          const summary = el(
            "summary",
            "",
            "Found " + t.retrieved_doc_ids.length + " policy document(s) — Show IDs"
          );
          details.appendChild(summary);
          const docList = el("div", "tool-badge-list");
          t.retrieved_doc_ids.forEach((docId) => {
            docList.appendChild(el("span", "doc-badge", docId));
          });
          details.appendChild(docList);
          card.appendChild(details);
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

    const tagEl = document.getElementById("detail-tag");
    tagEl.className = tagClass(detail.tag);
    tagEl.textContent = detail.tag + " · " + detail.task_id + " (Trial " + detail.trial_idx + ")";
    document.getElementById("detail-title").textContent = detail.title;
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

  async function loadSandboxMetadata() {
    const resp = await fetch("/api/sandbox/scenarios");
    const data = await resp.json();
    state.sandboxEnabled = Boolean(data.sandbox_enabled);
    state.sandboxScenarios = data.scenarios || [];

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
  }

  function updateScenarioHint() {
    const select = document.getElementById("sandbox-scenario");
    const sc = state.sandboxScenarios.find((item) => item.scenario_id === select.value);
    const hint = document.getElementById("sandbox-scenario-hint");
    const expected = document.getElementById("sandbox-expected-outcome");
    if (sc) {
      state.sandboxSuggestedPrompt = sc.suggested_prompt;
      hint.textContent = sc.subtitle;
      expected.textContent = sc.policy_outcome;
    }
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
      row.appendChild(
        el(
          "span",
          "tel-pill " + (c.fee_waived ? "ok" : "neutral"),
          c.fee_waived ? "Fee Waived: Yes" : "Fee Waived: No"
        )
      );
      box.appendChild(row);
    });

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
        chatWin.appendChild(el("div", "chat-msg " + m.role, m.content));
      });
      chatWin.scrollTop = chatWin.scrollHeight;
    }
  }

  function setSandboxInteractive(active) {
    document.getElementById("btn-reset-session").disabled = !active;
    document.getElementById("sandbox-message-input").disabled = !active;
    document.getElementById("btn-fill-prompt").disabled = !active;
    document.getElementById("btn-send-message").disabled = !active;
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
      sendBtn.disabled = false;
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
    document.getElementById("tab-btn-overview").addEventListener("click", () => switchTab("overview"));
    document.getElementById("tab-btn-replays").addEventListener("click", () => switchTab("replays"));
    document.getElementById("tab-btn-sandbox").addEventListener("click", () => switchTab("sandbox"));
    document.getElementById("btn-cta-replays").addEventListener("click", () => switchTab("replays"));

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

    document.getElementById("sandbox-scenario").addEventListener("change", updateScenarioHint);
    document.getElementById("btn-start-session").addEventListener("click", startSandboxSession);
    document.getElementById("btn-reset-session").addEventListener("click", resetSandboxSession);
    document.getElementById("sandbox-chat-form").addEventListener("submit", sendSandboxMessage);
    document.getElementById("btn-fill-prompt").addEventListener("click", () => {
      document.getElementById("sandbox-message-input").value = state.sandboxSuggestedPrompt;
    });
  }

  wireEvents();
  loadHealth();
  loadReplays();
  loadSandboxMetadata();
})();
