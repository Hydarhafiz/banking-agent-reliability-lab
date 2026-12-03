(function () {
  "use strict";

  const state = {
    manifest: null,
    activeScenarioId: null,
    activeScenarioDetail: null,
    scrubberStep: null, // null = show all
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
    const isReplay = tabName === "replay";
    document.getElementById("tab-btn-replay").classList.toggle("active", isReplay);
    document.getElementById("tab-btn-sandbox").classList.toggle("active", !isReplay);
    document.getElementById("tab-replay").hidden = !isReplay;
    document.getElementById("tab-sandbox").hidden = isReplay;
  }

  async function loadHealth() {
    const pill = document.getElementById("health-pill");
    try {
      const resp = await fetch("/health");
      const data = await resp.json();
      pill.textContent =
        "agent_core " + data.agent_core_version + " · " + data.replay_scenarios_loaded + " replays";
    } catch (_err) {
      pill.textContent = "Health check unavailable";
    }
  }

  async function loadReplays() {
    const container = document.getElementById("replay-scenario-list");
    try {
      const resp = await fetch("/api/replays");
      const manifest = await resp.json();
      state.manifest = manifest;
      if (manifest.evaluation_scope && manifest.evaluation_scope.disclaimer) {
        document.getElementById("eval-disclaimer").textContent =
          manifest.evaluation_scope.disclaimer +
          " Public Trace Replay runs at $0 API cost from static sanitized JSON bundles.";
      }
      renderScenarioCards(manifest.scenarios || []);
      if (manifest.scenarios && manifest.scenarios.length > 0) {
        await selectReplayScenario(manifest.scenarios[0].scenario_id);
      }
    } catch (_err) {
      clear(container);
      container.appendChild(el("div", "loading-box", "Failed to load replay manifest."));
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
      top.appendChild(el("span", "scenario-card-scores", sc.task_id + " (trial " + sc.trial_idx + ")"));
      card.appendChild(top);
      card.appendChild(el("h3", "", sc.title));
      card.appendChild(
        el(
          "div",
          "scenario-card-scores",
          "H0: " + sc.h0_passes_of_4 + "/4 → H2: " + sc.h2_passes_of_4 + "/4"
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
    const detail = await resp.json();
    state.activeScenarioDetail = detail;
    renderScenarioDetail();
  }

  function renderArmMetrics(containerId, arm) {
    const box = document.getElementById(containerId);
    clear(box);
    const items = [
      ["Action Comp.*", arm.action_completion_pct !== null ? arm.action_completion_pct + "%" : "N/A"],
      ["Doc Recall", arm.doc_recall_pct !== null ? arm.doc_recall_pct + "%" : "N/A"],
      ["Guard Triggers", arm.guard_triggers_recovered + "/" + arm.guard_triggers_count],
      ["Agent Turns", String(arm.agent_turns)],
      ["Latency", arm.latency_s + "s"],
      ["Billed Cost", "$" + Number(arm.actual_billed_cost_usd).toFixed(4)],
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
    if (triggers.length === 0) {
      strip.textContent = arm.guardrails_enabled
        ? "Guardrails ON · 0 interceptions needed in this trial"
        : "Guardrails OFF (Unguarded baseline)";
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
      "Guardrail Recoveries (" +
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

  function buildTimelineEntries(arm) {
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
      entries.push({ kind: "turn", turn: turns[i] });
    }
    if (guardsByIndex.has(turns.length)) {
      guardsByIndex.get(turns.length).forEach((g) => entries.push({ kind: "guard", guard: g }));
    }
    return entries;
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
        const status = g.recovered ? "Recovered in-turn ✓" : "Unrecovered";
        card.appendChild(
          el("div", "guard-card-title", "Guardrail Intercept → Recovery (" + g.guard_type + ")")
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
      const roleLabel =
        t.role === "tool" && t.tool_name ? "tool · " + t.tool_name : t.role;
      head.appendChild(el("span", "", roleLabel));
      head.appendChild(el("span", "", "step " + t.step_idx));
      card.appendChild(head);

      if (t.tool_calls && t.tool_calls.length > 0) {
        const tcList = el("div", "tool-badge-list");
        t.tool_calls.forEach((tc) => {
          const argPreview = Object.entries(tc.arguments || {})
            .map(([k, v]) => k + "=" + JSON.stringify(v))
            .join(", ");
          tcList.appendChild(
            el("span", "tool-badge", tc.name + "(" + argPreview.slice(0, 110) + ")")
          );
        });
        card.appendChild(tcList);
      }

      if (t.retrieved_doc_ids && t.retrieved_doc_ids.length > 0) {
        const docList = el("div", "tool-badge-list");
        t.retrieved_doc_ids.forEach((docId) => {
          docList.appendChild(el("span", "doc-badge", "ID: " + docId));
        });
        card.appendChild(docList);
      }

      if (t.content) {
        const text = t.role === "tool" && t.tool_summary ? t.tool_summary + "\n\n" + t.content : t.content;
        card.appendChild(el("div", "turn-body", text));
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
    tagEl.textContent = detail.tag + " · " + detail.task_id + " (trial " + detail.trial_idx + ")";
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

    const h0Entries = buildTimelineEntries(h0);
    const h2Entries = buildTimelineEntries(h2);
    const maxTotal = Math.max(h0Entries.length, h2Entries.length);

    if (state.scrubberStep !== null) {
      state.scrubberStep = Math.max(1, Math.min(state.scrubberStep, maxTotal));
    }
    const statusText =
      state.scrubberStep === null ? "All (" + maxTotal + ")" : "Step " + state.scrubberStep + " / " + maxTotal;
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
    if (sc) {
      state.sandboxSuggestedPrompt = sc.suggested_prompt;
      hint.textContent = sc.subtitle + " (" + sc.policy_outcome + ")";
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

  function renderSandboxState(snapshot) {
    document.getElementById("tel-turns").textContent =
      snapshot.turns_used + " / " + snapshot.max_turns;
    document.getElementById("tel-cost").textContent =
      "$" + snapshot.cost_usd + " / $" + snapshot.max_cost_usd;
    document.getElementById("tel-status").textContent =
      snapshot.stopped_reason || "active";

    document.getElementById("tel-db").textContent = JSON.stringify(snapshot.db_summary, null, 2);

    const guards = snapshot.all_guard_triggers || [];
    document.getElementById("tel-guards").textContent =
      guards.length === 0 ? "None triggered yet." : JSON.stringify(guards, null, 2);

    if (snapshot.turn_tool_calls) {
      document.getElementById("tel-tools").textContent =
        snapshot.turn_tool_calls.length === 0
          ? "No tool calls in last turn."
          : JSON.stringify(snapshot.turn_tool_calls, null, 2);
    } else {
      document.getElementById("tel-tools").textContent = "Session ready.";
    }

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
    document.getElementById("tab-btn-replay").addEventListener("click", () => switchTab("replay"));
    document.getElementById("tab-btn-sandbox").addEventListener("click", () => switchTab("sandbox"));

    document.getElementById("btn-prev-turn").addEventListener("click", () => {
      if (!state.activeScenarioDetail) return;
      if (state.scrubberStep === null) {
        state.scrubberStep = 1;
      } else {
        state.scrubberStep = Math.max(1, state.scrubberStep - 1);
      }
      renderScenarioDetail();
    });

    document.getElementById("btn-next-turn").addEventListener("click", () => {
      if (!state.activeScenarioDetail) return;
      if (state.scrubberStep === null) {
        state.scrubberStep = 1;
      } else {
        state.scrubberStep += 1;
      }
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
