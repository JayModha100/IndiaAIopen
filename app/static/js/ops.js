(function () {
  "use strict";

  const TERMINAL_STATES = new Set(["resolved", "opted_out", "closed_abusive"]);

  let activeNav = "queue";
  let activeBucket = "action";
  let queueOffset = 0;
  let queueLimit = 50;
  let queueRequest = 0;
  let queueHasMore = false;
  let selectedConversationId = null;
  let currentDetail = null;
  let pollWatcherTimer = null;
  const knownBrands = new Set();

  const el = (id) => document.getElementById(id);

  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  const drawer = el("drawer");
  let detailRequest = 0;
  const pendingActions = new Set();
  let errorTimer;

  function showError(message) {
    const banner = el("error-banner");
    (drawer.open ? drawer : el("sync-status").parentNode).prepend(banner);
    el("error-banner-text").textContent = message;
    clearTimeout(errorTimer);
    errorTimer = setTimeout(clearError, 7000);
    banner.classList.remove("hidden");
  }

  function clearError() {
    el("error-banner").classList.add("hidden");
    el("error-banner-text").textContent = "";
  }

  function formatDuration(seconds) {
    if (seconds === null || seconds === undefined || Number.isNaN(seconds)) {
      return "—";
    }
    const total = Math.max(0, Math.round(Number(seconds)));
    if (total < 60) return total + "s";
    const mins = Math.round(total / 60);
    if (mins < 60) return mins + "m";
    const hrs = Math.floor(mins / 60);
    const rem = mins % 60;
    return rem > 0 ? hrs + "h " + rem + "m" : hrs + "h";
  }

  function formatTimestamp(iso) {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleString();
    } catch (_err) {
      return String(iso);
    }
  }

  async function apiFetch(url, options) {
    const resp = await fetch(
      url,
      Object.assign({ credentials: "same-origin" }, options || {})
    );
    if (!resp.ok) {
      let detail = "Request failed (" + resp.status + ")";
      try {
        const data = await resp.json();
        if (data && data.detail) detail = String(data.detail);
      } catch (_err) {}
      const err = new Error(detail);
      err.status = resp.status;
      throw err;
    }
    return resp.json();
  }

  function setNav(navName) {
    activeNav = navName;
    el("page-title").textContent = document.querySelector('[data-nav="' + navName + '"]').textContent;
    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.setAttribute("aria-current", btn.dataset.nav === navName ? "page" : "false");
      btn.classList.toggle("active", btn.getAttribute("data-nav") === navName);
    });
    el("view-queue").classList.toggle("hidden", navName !== "queue");
    el("view-analytics").classList.toggle("hidden", navName !== "analytics");
    el("view-health").classList.toggle("hidden", navName !== "health");
    refreshActiveView();
  }

  function updateBrandOptions(conversations) {
    const select = el("filter-brand");
    const prev = select.value;
    conversations.forEach((item) => {
      const brand = item.shipment && item.shipment.brand;
      if (brand && !knownBrands.has(brand)) {
        knownBrands.add(brand);
        const opt = document.createElement("option");
        opt.value = brand;
        opt.textContent = brand;
        select.appendChild(opt);
      }
    });
    select.value = prev;
  }

  const languages = { en: "English", hinglish: "Hinglish", hi: "Hindi", ta: "Tamil" };
  const reasons = {
    CUSTOMER_NOT_REACHABLE: "Customer not reachable",
    ADDRESS_ISSUE: "Address issue",
    FUTURE_DELIVERY_REQUESTED: "Future delivery requested",
    CUSTOMER_REFUSED: "Customer refused",
    COD_NOT_READY: "COD not ready"
  };
  const label = value => value ? value.charAt(0).toUpperCase() + value.slice(1).replaceAll("_", " ") : "—";
  const number = value => Number.isFinite(value) ? value.toLocaleString("en-IN") : "—";
  const pct = value => Number.isFinite(value) ? value.toFixed(1) + "%" : "—";
  const money = value => Number.isFinite(value) ? "₹" + value.toFixed(4) : "—";
  const put = (id, value) => { el(id).textContent = value ?? "—"; };

  function append(parent, tag, text, style) {
    const node = document.createElement(tag);
    if (style) node.className = style;
    if (text != null) node.textContent = text;
    parent.appendChild(node);
    return node;
  }

  function priority(node, data) {
    node.textContent = label(data.rto_risk);
    node.className = "priority-pill priority-" + data.rto_risk;
    node.title = data.rto_risk_reason || "";
  }

  function status(node, ship, conv) {
    const code = ship.status || conv.state;
    const styles = { rescued: "good", escalated_ops: "attention", rto_confirmed: "warn", human_takeover: "owned" };
    node.className = "pill " + (styles[code] || "");
    node.textContent = code === "rto_confirmed" ? "RTO confirmed" : label(code);
    if (conv.human_takeover && code !== "human_takeover") node.textContent += " · Ops";
    node.title = label(conv.state);
  }

  async function loadMetrics() {
    const [m, action] = await Promise.all([
      apiFetch("/api/ops/metrics"),
      apiFetch("/api/ops/conversations?bucket=action&limit=1&offset=0")
    ]);
    put("metric-contacted", number(m.contacted));
    put("metric-contacted-sub", number(m.total_shipments) + " total shipments");
    put("metric-action", number(action.total));
    put("metric-rescued", number(m.rescued));
    put("metric-rescued-sub", pct(m.rescued_pct) + " of contacted");
    put("metric-closures", number(m.rto_confirmed) + " / " + number(m.opted_out));
  }

  function renderQueueTable(data) {
    const body = el("queue-table-body");
    body.replaceChildren();
    updateBrandOptions(data.conversations);
    if (!data.conversations.length) {
      append(append(body, "tr"), "td", "No conversations match these filters.").colSpan = 8;
    }
    for (const item of data.conversations) {
      const ship = item.shipment;
      const row = append(body, "tr", null, "queue-row");
      row.tabIndex = 0;
      row.dataset.id = item.id;
      row.setAttribute("aria-haspopup", "dialog");
      row.classList.toggle("selected", item.id === selectedConversationId);
      for (const value of [ship.awb, ship.brand, ship.customer_name,
        reasons[ship.reason_code] || ship.reason_code, languages[item.language] || item.language]) {
        append(row, "td", value || "—");
      }
      priority(append(append(row, "td"), "span"), item);
      append(row, "td", number(ship.attempt_no));
      status(append(append(row, "td"), "span"), ship, item);
      row.addEventListener("click", () => openCase(row));
      row.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openCase(row);
        }
      });
    }
  }

  function selectPane(id) {
    drawer.querySelectorAll("[data-pane]").forEach(button => {
      const active = button.dataset.pane === id;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
      el(button.dataset.pane).classList.toggle("hidden", !active);
    });
  }

  function openCase(row) {
    selectedConversationId = row.dataset.id;
    row.classList.add("selected");
    clearError();
    put("detail-awb", row.cells[0].textContent);
    put("detail-empty", "Loading case…");
    el("detail-empty").classList.remove("hidden");
    el("detail-panel").classList.add("hidden");
    el("ops-reply-input").value = "";
    drawer.querySelector("details").open = true;
    selectPane("thread");
    drawer.showModal();
    drawer.scrollTop = 0;
    loadConversationDetail(selectedConversationId).catch(err => put("detail-empty", err.message));
  }

  drawer.querySelectorAll("[data-pane]").forEach(button => {
    button.addEventListener("click", () => selectPane(button.dataset.pane));
  });
  el("close-case").addEventListener("click", () => drawer.close());
  drawer.addEventListener("click", event => {
    if (event.target === drawer && event.clientX < drawer.getBoundingClientRect().left) drawer.close();
  });
  drawer.addEventListener("close", () => {
    ++detailRequest;
    currentDetail = selectedConversationId = null;
    clearError();
    const row = document.querySelector(".queue-row.selected");
    if (row) {
      row.classList.remove("selected");
      row.focus({ preventScroll: true });
    }
  });

  function renderDetail(detail) {
    const firstLoad = !currentDetail;
    currentDetail = detail;
    el("detail-empty").classList.add("hidden");
    el("detail-panel").classList.remove("hidden");
    const { conversation: conv, shipment: ship } = detail;
    put("detail-awb", ship.awb);
    put("detail-meta", [ship.brand, ship.customer_name, reasons[ship.reason_code] || ship.reason_code].filter(Boolean).join(" · "));
    put("detail-phone", ship.customer_phone);
    const payment = ship.payment_mode === "PREPAID" && ship.payment_link ? "PREPAID_PENDING" : ship.payment_mode;
    put("detail-cod", payment === "COD" && ship.cod_amount != null ? "COD ₹" + ship.cod_amount : payment || "—");
    put("detail-scheduled", ship.next_attempt_date && ship.next_attempt_slot
      ? ship.next_attempt_date + " (" + ship.next_attempt_slot + ")" : "—");
    const action = ship.action_taken || ship.outcome_action;
    put("detail-outcome", action === "rto" ? "Return to origin" : label(action));
    put("detail-lang", languages[conv.language] || conv.language);
    put("detail-attempt", ship.attempt_no);
    put("detail-address", [ship.address_line1, ship.address_landmark, ship.address_city, ship.address_pincode].filter(Boolean).join(", ") || "—");
    const source = detail.resolution_source || conv.resolution_source;
    put("detail-resolution-source", source === "ai_agent" ? "AI agent" : label(source));
    priority(el("detail-priority-pill"), detail);
    put("detail-priority-reason", detail.rto_risk_reason);
    status(el("detail-status"), ship, conv);
    const chat = conv.channel === "web_chat";
    el("open-chat-link").hidden = !chat;
    el("open-chat-link").href = "/chat?conversation_id=" + encodeURIComponent(conv.id) + "&v=5";
    const stopped = conv.opted_out || ship.status === "opted_out";
    const closed = stopped || TERMINAL_STATES.has(conv.state) || !chat;
    const owned = conv.human_takeover;
    const escalated = conv.state === "escalated_ops";
    const takeover = el("takeover-btn");
    takeover.textContent = owned ? "Release Takeover" : "Enable Human Takeover";
    takeover.setAttribute("aria-pressed", String(Boolean(owned)));
    const pending = pendingActions.has(conv.id);
    takeover.disabled = closed || pending;
    el("reminder-btn").disabled = closed || owned || escalated || pending;
    el("voice-call-btn").disabled = closed || pending;
    el("detail-banner").classList.toggle("blocked", Boolean(stopped));
    put("detail-banner", stopped ? "Customer opted out (STOP). Replies and reminders are disabled."
      : closed ? "This conversation is closed."
      : owned ? "Human takeover is active. Automated replies and reminders are paused."
      : escalated ? "Escalated to Ops. Enable Human Takeover to reply." : "");
    const input = el("ops-reply-input");
    input.disabled = el("ops-reply-submit").disabled = closed || !owned || pending;
    input.placeholder = closed ? "Replies disabled" : owned ? "Type an Ops reply…" : "Enable Human Takeover to reply";

    const thread = el("message-thread");
    const follow = firstLoad || thread.scrollHeight - thread.scrollTop - thread.clientHeight < 32;
    const senders = { customer: "Customer", agent: "AI Agent", human_ops: "Ops", system: "System" };
    thread.replaceChildren();
    for (const message of detail.messages) {
      const bubble = append(thread, "div", null, "bubble " + message.sender);
      append(bubble, "b", senders[message.sender] || label(message.sender));
      append(bubble, "div", message.text);
      if (message.created_at) append(bubble, "time", formatTimestamp(message.created_at));
    }
    if (follow) thread.scrollTop = thread.scrollHeight;

    const history = el("history");
    history.replaceChildren();
    const events = [...detail.timeline].sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));
    if (!events.length) append(history, "li", "No timeline events recorded.");
    for (const event of events) {
      const row = append(history, "li");
      append(row, "b", event.summary || event.event_type);
      append(row, "small", event.event_type);
      append(row, "time", formatTimestamp(event.created_at));
    }
    const audit = el("audit");
    audit.replaceChildren();
    if (!detail.writebacks.length) append(audit, "article", "No write-backs recorded.");
    for (const entry of detail.writebacks) {
      const row = append(audit, "article");
      append(row, "strong", entry.intent_type + " · " + entry.status);
      append(row, "p", "HTTP " + (entry.response_status ?? "—") + " · Attempts " + number(entry.attempts));
      append(row, "code", "Idempotency-Key: " + entry.idempotency_key);
      append(row, "time", formatTimestamp(entry.updated_at));
    }
  }

  async function loadQueue() {
    const request = ++queueRequest;
    const params = new URLSearchParams();
    params.set("bucket", activeBucket);
    params.set("limit", String(queueLimit));
    if (el("filter-reason").value) params.set("reason_code", el("filter-reason").value);
    if (el("filter-language").value) params.set("language", el("filter-language").value);
    if (el("filter-brand").value) params.set("brand", el("filter-brand").value);
    if (el("filter-search").value.trim()) params.set("q", el("filter-search").value.trim());
    el("queue-prev").disabled = el("queue-next").disabled = true;
    try {
      while (request === queueRequest) {
        params.set("offset", String(queueOffset));
        const data = await apiFetch("/api/ops/conversations?" + params.toString());
        if (request !== queueRequest) return;
        if (queueOffset > 0 && queueOffset >= data.total) {
          queueOffset = Math.floor(Math.max(0, data.total - 1) / queueLimit) * queueLimit;
          el("queue-scroll").scrollTop = 0;
          continue;
        }
        queueHasMore = data.has_more;
        renderQueueTable(data);
        const end = data.offset + data.conversations.length;
        el("queue-range").textContent = data.total
          ? "Showing " + (data.offset + 1) + "–" + end + " of " + data.total
          : "Showing 0 of 0";
        break;
      }
    } catch (err) {
      if (request === queueRequest) throw err;
    } finally {
      if (request === queueRequest) {
        el("queue-prev").disabled = queueOffset === 0;
        el("queue-next").disabled = !queueHasMore;
      }
    }
  }

  function changeQueuePage(offset) {
    queueOffset = Math.max(0, offset);
    el("queue-scroll").scrollTop = 0;
    loadQueue().then(clearError).catch((err) => showError(err.message));
  }

  function resetQueue() {
    changeQueuePage(0);
  }

  async function loadConversationDetail(conversationId) {
    if (!conversationId) return;
    const request = ++detailRequest;
    const detail = await apiFetch(
      "/api/ops/conversations/" + encodeURIComponent(conversationId)
    );
    if (request === detailRequest && conversationId === selectedConversationId && drawer.open) renderDetail(detail);
  }

  function breakdown(id, rows, fields) {
    const body = el(id);
    body.replaceChildren();
    if (!rows.length) append(append(body, "tr"), "td", "No records yet.").colSpan = fields.length;
    for (const row of rows) {
      const tr = append(body, "tr");
      for (const field of fields) {
        const value = row[field];
        append(tr, "td", field === "rescued_pct" ? pct(value)
          : field === "reason_code" ? reasons[value] || value
          : field === "language" ? languages[value] || value : number(value));
      }
    }
  }

  async function loadAnalytics() {
    const data = await apiFetch("/api/ops/analytics");
    const { funnel: f, unit_economics: u } = data;
    put("rate", pct(f.rescued_pct));
    put("rescues", number(f.rescued));
    put("median", formatDuration(f.median_time_to_resolve_seconds));
    put("cost", f.rescued > 0 ? money(u.cost_per_rescued_inr) : "—");
    put("cost-sub", "LLM only · All-in target ≤ ₹" + number(u.target_cost_per_rescued_inr));
    put("analytics-data-scope", data.data_scope === "web_chat_only"
      ? "Web chat only · Evaluation runs excluded" : data.data_scope);
    const stages = el("progression");
    stages.replaceChildren();
    for (const [name, value] of [["Total NDRs", f.total_shipments], ["Contacted", f.contacted], ["Replied", f.replied]]) {
      append(append(stages, "div", name), "strong", number(value));
    }
    const outcomes = el("outcomes");
    outcomes.replaceChildren();
    const split = [
      ["Rescued", f.rescued], ["Escalated to Ops", f.escalated_ops], ["RTO Confirmed", f.rto_confirmed],
      ["Opted Out", f.opted_out], ["Closed (Abusive)", f.closed_abusive]
    ];
    // Escalation can occur without a reply. Use all shipments as the denominator.
    const remaining = f.total_shipments - split.reduce((sum, [, value]) => sum + value, 0);
    if (remaining >= 0) split.push(["Other / pending", remaining]);
    for (const [name, value] of split) {
      const row = append(outcomes, "div", name);
      append(row, "strong", number(value));
      if (f.total_shipments > 0 && Number.isFinite(value)) {
        const bar = append(row, "progress");
        bar.max = f.total_shipments;
        bar.value = value;
        bar.setAttribute("aria-label", name + " of total NDRs");
      }
    }
    breakdown("analytics-reason-body", data.by_reason,
      ["reason_code", "total", "contacted", "rescued", "rescued_pct", "rto_confirmed", "escalated_ops"]);
    breakdown("analytics-lang-body", data.by_language,
      ["language", "total", "rescued", "rescued_pct", "human_takeover"]);
    const dl = el("economics");
    dl.replaceChildren();
    const savings = u.potential_rto_cost_avoided_inr ?? u.estimated_rto_savings_inr;
    for (const [name, value] of [
      ["LLM calls", number(u.total_llm_calls)], ["Failures", number(u.llm_failures)],
      ["Prompt tokens", number(u.total_prompt_tokens)], ["Completion tokens", number(u.total_completion_tokens)],
      ["Total tokens", number(u.total_tokens)], ["Total model cost at list price", money(u.total_cost_inr)],
      ["Free tier billed", money(u.free_tier_billed_inr)], ["Deterministic resolutions", pct(u.deterministic_resolution_pct)],
      ["Potential RTO savings", money(savings) + " · ₹175 midpoint estimate based on write-backs. Deliveries unverified."]
    ]) {
      append(dl, "dt", name);
      append(dl, "dd", value);
    }
  }

  function flag(value, yes = "Enabled", no = "Disabled") {
    return value === true ? yes : value === false ? no : "—";
  }

  async function loadSystemHealth() {
    const h = await apiFetch("/api/ops/system-health");
    for (const [id, value] of [["health-tms-key", h.tms.api_key_configured], ["health-llm-key", h.llm.api_key_configured]]) {
      put(id, flag(value, "Configured", "Not configured"));
      el(id).classList.toggle("good", value === true);
    }
    put("health-db-connected", flag(h.database.connected, "Connected", "Disconnected"));
    el("health-db-connected").classList.toggle("good", h.database.connected === true);
    put("health-db-backend", h.database.backend);
    let host;
    try { host = new URL(h.tms.base_url).host; } catch { host = "—"; }
    put("health-tms-url", host);
    put("health-poller", flag(h.poller_enabled));
    put("health-llm-model", h.llm.model);
    put("health-eval-hooks", flag(h.eval_hooks_enabled));
    put("health-webhook-url", h.webhook_path);
    el("copy-webhook-btn").disabled = !h.webhook_path;
    if (h.openapi_docs_path === "/docs") el("health-docs-link").href = h.openapi_docs_path;
  }

  async function refreshActiveView() {
    try {
      const jobs = [];
      if (activeNav === "queue") {
        jobs.push(loadMetrics(), loadQueue());
        if (selectedConversationId) {
          jobs.push(loadConversationDetail(selectedConversationId));
        }
      } else if (activeNav === "analytics") {
        jobs.push(loadAnalytics());
      } else if (activeNav === "health") {
        jobs.push(loadSystemHealth());
      }
      await Promise.all(jobs);
      clearError();
    } catch (err) {
      showError(err.message || "Failed to refresh Ops data.");
    }
  }

  function renderPollStatus(st) {
    if (!st || st.status === "idle") return;
    if (st.status === "running") {
      el("sync-status").textContent =
        "Background sync running (run " +
        String(st.run_id || "").slice(0, 8) +
        ", max_pages=" +
        (st.max_pages ?? "—") +
        ")...";
      return;
    }
    if (st.status === "completed") {
      const p = st.poll || {};
      const r = st.reminders || {};
      el("sync-status").textContent =
        "Sync complete: fetched " +
        (p.fetched ?? "—") +
        ", ingested " +
        (p.ingested ?? "—") +
        ", started " +
        (p.conversations_started ?? "—") +
        ", reminded " +
        (r.reminded ?? "—") +
        ", escalated " +
        (r.escalated ?? "—");
      return;
    }
    if (st.status === "failed") {
      el("sync-status").textContent = "Sync failed (" + (st.error_type || "error") + ")";
    }
  }

  function stopPollWatcher() {
    if (pollWatcherTimer !== null) {
      clearInterval(pollWatcherTimer);
      pollWatcherTimer = null;
    }
    el("sync-ndrs-btn").disabled = false;
  }

  function startPollWatcher() {
    stopPollWatcher();
    el("sync-ndrs-btn").disabled = true;
    pollWatcherTimer = setInterval(async () => {
      if (document.hidden) return;
      try {
        const st = await apiFetch("/api/ops/poll/status");
        renderPollStatus(st);
        clearError();
        if (st.status !== "running") {
          stopPollWatcher();
          await refreshActiveView();
        }
      } catch (err) {
        stopPollWatcher();
        showError(err.message);
      }
    }, 1000);
  }

  // Event bindings
  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => setNav(btn.getAttribute("data-nav")));
  });

  document.querySelectorAll("[data-bucket]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeBucket = btn.getAttribute("data-bucket");
      document.querySelectorAll("[data-bucket]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.bucket === activeBucket));
        b.classList.toggle("active", b.getAttribute("data-bucket") === activeBucket);
      });
      resetQueue();
    });
  });

  el("error-banner-dismiss").addEventListener("click", clearError);

  el("sync-ndrs-btn").addEventListener("click", async () => {
    clearError();
    el("sync-status").textContent = "Starting bounded background sync...";
    try {
      el("sync-ndrs-btn").disabled = true;
      const started = await apiFetch("/api/ops/poll", { method: "POST" });
      renderPollStatus(started);
      startPollWatcher();
    } catch (err) {
      if (err.status === 409) {
        el("sync-status").textContent = "A sync job is already running; tracking progress...";
        startPollWatcher();
      } else {
        stopPollWatcher();
        showError(err.message);
        el("sync-status").textContent = "";
      }
    }
  });

  async function caseAction(action, payload) {
    if (!currentDetail) return;
    const id = currentDetail.conversation.id;
    if (pendingActions.has(id)) return;
    pendingActions.add(id);
    const input = el("ops-reply-input");
    for (const control of ["takeover-btn", "reminder-btn", "voice-call-btn", "ops-reply-submit", "ops-reply-input"]) {
      el(control).disabled = true;
    }
    ++detailRequest;
    let failure;
    let result;
    try {
      result = await apiFetch("/api/ops/conversations/" + encodeURIComponent(id) + "/" + action, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (action === "reply" && selectedConversationId === id) input.value = "";
    } catch (err) {
      failure = err;
    }
    pendingActions.delete(id);
    await refreshActiveView();
    if (failure && id === selectedConversationId) showError(failure.message);
    else if (action === "voice-call" && result?.spoken_text && id === selectedConversationId) {
      put("detail-banner", "Outbound Voice Call (" + (result.bcp47_lang || "en-IN") + "): " + result.spoken_text);
    }
  }

  el("takeover-btn").addEventListener("click", () => {
    if (currentDetail) caseAction("takeover", { enabled: !currentDetail.conversation.human_takeover });
  });
  el("reminder-btn").addEventListener("click", () => caseAction("reminder"));
  el("voice-call-btn").addEventListener("click", () => caseAction("voice-call", {}));
  el("ops-reply-form").addEventListener("submit", event => {
    event.preventDefault();
    const text = el("ops-reply-input").value.trim();
    if (text && !el("ops-reply-submit").disabled) caseAction("reply", { text });
  });

  el("copy-webhook-btn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(window.location.origin + el("health-webhook-url").textContent);
      put("copy-webhook-msg", "Copied");
    } catch {
      put("copy-webhook-msg", "Copy unavailable");
    }
    setTimeout(() => put("copy-webhook-msg", ""), 2500);
  });

  ["filter-reason", "filter-language", "filter-brand"].forEach((id) => {
    el(id).addEventListener("change", resetQueue);
  });
  el("filter-search").addEventListener("input", resetQueue);
  el("queue-page-size").addEventListener("change", () => {
    queueLimit = Number(el("queue-page-size").value);
    resetQueue();
  });
  el("queue-prev").addEventListener("click", () => changeQueuePage(queueOffset - queueLimit));
  el("queue-next").addEventListener("click", () => changeQueuePage(queueOffset + queueLimit));

  // Auto-refresh OFF by default; runs every 5s ONLY when enabled AND tab is visible
  setInterval(() => {
    if (el("auto-refresh-toggle").checked && !document.hidden) {
      refreshActiveView();
    }
  }, 5000);

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && el("auto-refresh-toggle").checked) {
      refreshActiveView();
    }
  });

  // Initial load + check if a background poll is currently active
  refreshActiveView();
  apiFetch("/api/ops/poll/status")
    .then((st) => {
      renderPollStatus(st);
      if (st.status === "running") {
        startPollWatcher();
      }
    })
    .catch(() => {});
})();
