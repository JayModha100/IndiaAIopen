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

  function showError(message) {
    const banner = el("error-banner");
    el("error-banner-text").textContent = message;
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

  function priorityClass(tier) {
    if (tier === "high") return "priority-pill priority-high";
    if (tier === "medium") return "priority-pill priority-medium";
    return "priority-pill priority-low";
  }

  function priorityLabel(tier) {
    if (tier === "high") return "High";
    if (tier === "medium") return "Medium";
    return "Low";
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
    document.querySelectorAll("[data-nav]").forEach((btn) => {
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

  async function loadMetrics() {
    const m = await apiFetch("/api/ops/metrics");
    el("metric-contacted").textContent = String(m.contacted ?? 0);
    el("metric-contacted-sub").textContent = (m.total_shipments ?? 0) + " shipments";
    el("metric-resolved").textContent = String(m.resolved ?? 0);
    el("metric-rescued-pct").textContent = Number(m.rescued_pct ?? 0).toFixed(1) + "%";
    el("metric-rescued-sub").textContent = (m.rescued ?? 0) + " / " + (m.contacted ?? 0) + " contacted";
    el("metric-rto").textContent = String(m.rto_confirmed ?? 0);
    el("metric-opted-out").textContent = String(m.opted_out ?? 0);
    el("metric-escalated").textContent = String(m.escalated_ops ?? 0);
    el("metric-median-resolve").textContent = formatDuration(m.median_time_to_resolve_seconds);
  }

  function renderQueueTable(data) {
    const tbody = el("queue-table-body");
    clearChildren(tbody);
    const conversations = Array.isArray(data.conversations) ? data.conversations : [];
    updateBrandOptions(conversations);
    el("conversation-count").textContent =
      conversations.length + " of " + (data.total ?? conversations.length);

    if (conversations.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 8;
      td.className = "px-4 py-6 text-center text-slate-500";
      td.textContent = "No conversations match the current queue bucket and filters.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    conversations.forEach((item) => {
      const ship = item.shipment || {};
      const tr = document.createElement("tr");
      tr.className =
        "queue-row hover:bg-slate-50 cursor-pointer transition " +
        (item.id === selectedConversationId ? "selected" : "");

      const tdAwb = document.createElement("td");
      tdAwb.className = "px-3 py-2 font-mono font-semibold text-slate-900 whitespace-nowrap";
      tdAwb.textContent = ship.awb || item.awb;

      const tdBrand = document.createElement("td");
      tdBrand.className = "px-3 py-2 text-slate-700";
      tdBrand.textContent = ship.brand || "—";

      const tdCust = document.createElement("td");
      tdCust.className = "px-3 py-2 text-slate-700";
      tdCust.textContent = ship.customer_name || "Customer";

      const tdReason = document.createElement("td");
      tdReason.className = "px-3 py-2 text-slate-600";
      tdReason.textContent = ship.reason_code || "";

      const tdLang = document.createElement("td");
      tdLang.className = "px-3 py-2";
      const langBadge = document.createElement("span");
      langBadge.className = "px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 font-medium";
      langBadge.textContent = item.language || "en";
      tdLang.appendChild(langBadge);

      const tdPriority = document.createElement("td");
      tdPriority.className = "px-3 py-2";
      const pill = document.createElement("span");
      pill.className = priorityClass(item.rto_risk);
      pill.textContent = priorityLabel(item.rto_risk);
      if (item.rto_risk_reason) {
        pill.title = item.rto_risk_reason;
      }
      tdPriority.appendChild(pill);

      const tdAttempts = document.createElement("td");
      tdAttempts.className = "px-3 py-2 text-center text-slate-700";
      tdAttempts.textContent = String(ship.attempt_no ?? 1);

      const tdStatus = document.createElement("td");
      tdStatus.className = "px-3 py-2 whitespace-nowrap";
      const stBadge = document.createElement("span");
      stBadge.className = "px-2 py-0.5 rounded-full bg-slate-100 text-slate-800 font-semibold";
      stBadge.textContent = ship.status || item.state;
      tdStatus.appendChild(stBadge);

      if (item.human_takeover) {
        const tk = document.createElement("span");
        tk.className = "ml-1 px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800 font-semibold text-[10px]";
        tk.textContent = "OPS";
        tdStatus.appendChild(tk);
      }

      tr.appendChild(tdAwb);
      tr.appendChild(tdBrand);
      tr.appendChild(tdCust);
      tr.appendChild(tdReason);
      tr.appendChild(tdLang);
      tr.appendChild(tdPriority);
      tr.appendChild(tdAttempts);
      tr.appendChild(tdStatus);

      tr.addEventListener("click", () => {
        selectedConversationId = item.id;
        renderQueueTable(data);
        loadConversationDetail(item.id).catch((err) => showError(err.message));
      });
      tbody.appendChild(tr);
    });
  }

  function renderDetail(detail) {
    currentDetail = detail;
    el("detail-empty").classList.add("hidden");
    el("detail-panel").classList.remove("hidden");

    const conv = detail.conversation;
    const ship = detail.shipment;

    el("detail-awb").textContent = ship.awb;
    el("detail-status").textContent = ship.status + " (" + conv.state + ")";
    el("detail-lang").textContent = conv.language;
    el("detail-resolution-source").textContent =
      "Source: " + (detail.resolution_source || conv.resolution_source || "pending");
    el("detail-meta").textContent =
      (ship.brand || "Dellivery") +
      " • " +
      ship.reason_code +
      " • " +
      (ship.customer_name || "Customer");

    const priorityTier = detail.rto_risk || conv.rto_risk || "low";
    const priorityRule = detail.rto_risk_reason || conv.rto_risk_reason || "";
    const pPill = el("detail-priority-pill");
    pPill.className = priorityClass(priorityTier);
    pPill.textContent = "Priority: " + priorityLabel(priorityTier);
    pPill.title = priorityRule;
    el("detail-priority-reason").textContent = priorityRule;

    el("detail-cod").textContent =
      ship.cod_amount !== null && ship.cod_amount !== undefined
        ? "Rs " + ship.cod_amount + " (" + (ship.payment_mode || "COD") + ")"
        : ship.payment_mode || "COD";
    el("detail-phone").textContent = ship.customer_phone || "—";
    el("detail-pincode").textContent = ship.address_pincode || "—";
    el("detail-attempt").textContent = String(ship.attempt_no ?? 1);

    const addrParts = [
      ship.address_line1,
      ship.address_landmark,
      ship.address_city,
      ship.address_pincode,
    ].filter(Boolean);
    el("detail-address").textContent = addrParts.length ? addrParts.join(", ") : "—";

    const chatLink = el("open-chat-link");
    if (conv.channel === "web_chat") {
      chatLink.href = "/chat?conversation_id=" + encodeURIComponent(conv.id);
      chatLink.classList.remove("hidden");
    } else {
      chatLink.href = "#";
      chatLink.classList.add("hidden");
    }

    const isOptedOut = Boolean(conv.opted_out || ship.status === "opted_out");
    const isTerminal = TERMINAL_STATES.has(conv.state);

    const takeoverBtn = el("takeover-btn");
    if (conv.human_takeover) {
      takeoverBtn.textContent = "Release Takeover";
      takeoverBtn.className =
        "text-xs font-semibold px-3 py-1.5 rounded-md border border-indigo-600 bg-indigo-600 text-white hover:bg-indigo-500 transition";
    } else {
      takeoverBtn.textContent = "Enable Human Takeover";
      takeoverBtn.className =
        "text-xs font-semibold px-3 py-1.5 rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-100 transition";
    }
    takeoverBtn.disabled = isOptedOut || isTerminal;
    takeoverBtn.classList.toggle("opacity-40", takeoverBtn.disabled);

    const reminderBtn = el("reminder-btn");
    reminderBtn.disabled =
      isOptedOut ||
      isTerminal ||
      conv.state === "escalated_ops" ||
      conv.channel !== "web_chat" ||
      Boolean(conv.human_takeover);
    reminderBtn.classList.toggle("opacity-40", reminderBtn.disabled);

    const banner = el("detail-banner");
    if (isOptedOut) {
      banner.textContent = "Customer opted out (STOP). Outbound messages and reminders are permanently disabled.";
      banner.className =
        "text-xs font-medium px-3 py-2 rounded-md bg-rose-50 text-rose-800 border border-rose-200";
      banner.classList.remove("hidden");
    } else if (conv.human_takeover && !isTerminal) {
      banner.textContent = "Human Takeover is ACTIVE. AI auto-replies and automated reminders are paused.";
      banner.className =
        "text-xs font-medium px-3 py-2 rounded-md bg-indigo-50 text-indigo-800 border border-indigo-200";
      banner.classList.remove("hidden");
    } else if (conv.state === "escalated_ops") {
      banner.textContent = "Escalated to Ops. Enable Human Takeover to reply manually.";
      banner.className =
        "text-xs font-medium px-3 py-2 rounded-md bg-amber-50 text-amber-800 border border-amber-200";
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    const replyInput = el("ops-reply-input");
    const replySubmit = el("ops-reply-submit");
    const canReply = Boolean(conv.human_takeover) && !isOptedOut && !isTerminal;
    replyInput.disabled = !canReply;
    replySubmit.disabled = !canReply;
    replyInput.placeholder = isOptedOut
      ? "Blocked: customer opted out"
      : isTerminal
      ? "Conversation closed (" + conv.state + ")"
      : conv.human_takeover
      ? "Type manual ops reply..."
      : "Enable Human Takeover to send a manual ops reply...";

    // Render message thread strictly via textContent
    const thread = el("message-thread");
    clearChildren(thread);
    (detail.messages || []).forEach((msg) => {
      const wrapper = document.createElement("div");
      const isCustomer = msg.sender === "customer";
      wrapper.className = "flex flex-col " + (isCustomer ? "items-start" : "items-end");

      const bubble = document.createElement("div");
      bubble.className =
        "max-w-[82%] rounded-lg px-3 py-2 text-xs sm:text-sm shadow-sm " +
        (isCustomer
          ? "bg-white border border-slate-200 text-slate-900"
          : msg.sender === "human_ops"
          ? "bg-indigo-600 text-white"
          : "bg-emerald-600 text-white");

      const roleLabel = document.createElement("div");
      roleLabel.className = "text-[10px] font-semibold uppercase opacity-80 mb-0.5";
      roleLabel.textContent = msg.sender;

      const bodyText = document.createElement("div");
      bodyText.className = "whitespace-pre-wrap break-words";
      bodyText.textContent = msg.text;

      const ts = document.createElement("div");
      ts.className = "text-[10px] opacity-75 mt-1 text-right";
      ts.textContent = formatTimestamp(msg.created_at);

      bubble.appendChild(roleLabel);
      bubble.appendChild(bodyText);
      bubble.appendChild(ts);
      wrapper.appendChild(bubble);
      thread.appendChild(wrapper);
    });
    thread.scrollTop = thread.scrollHeight;

    // Render TMS Write-Back Ledger cards strictly via textContent
    const wbList = el("writebacks-list");
    clearChildren(wbList);
    const writebacks = Array.isArray(detail.writebacks) ? detail.writebacks : [];
    el("writebacks-count").textContent = writebacks.length + " entries";
    if (writebacks.length === 0) {
      const emptyWb = document.createElement("div");
      emptyWb.className = "p-3 text-xs text-slate-400";
      emptyWb.textContent = "No TMS write-back intents recorded yet.";
      wbList.appendChild(emptyWb);
    } else {
      writebacks.forEach((wb) => {
        const card = document.createElement("div");
        card.className = "p-3 text-xs space-y-1";

        const top = document.createElement("div");
        top.className = "flex items-center justify-between gap-2";

        const intentEl = document.createElement("span");
        intentEl.className = "font-semibold text-slate-800";
        intentEl.textContent = wb.intent_type;

        const stEl = document.createElement("span");
        stEl.className =
          "px-2 py-0.5 rounded-full text-[11px] font-semibold " +
          (wb.status === "succeeded"
            ? "bg-emerald-100 text-emerald-800"
            : wb.status === "pending"
            ? "bg-amber-100 text-amber-800"
            : "bg-rose-100 text-rose-800");
        stEl.textContent =
          wb.status + (wb.response_status ? " (" + wb.response_status + ")" : "");

        top.appendChild(intentEl);
        top.appendChild(stEl);

        const keyLine = document.createElement("div");
        keyLine.className = "font-mono text-[11px] text-slate-600 break-all";
        keyLine.textContent = "Idempotency-Key: " + wb.idempotency_key;

        const metaLine = document.createElement("div");
        metaLine.className = "text-[11px] text-slate-400";
        metaLine.textContent =
          "Attempts: " + (wb.attempts ?? 0) + " • " + formatTimestamp(wb.updated_at);

        card.appendChild(top);
        card.appendChild(keyLine);
        card.appendChild(metaLine);
        wbList.appendChild(card);
      });
    }

    // Render Timeline strictly via textContent
    const timelineEl = el("shipment-timeline");
    clearChildren(timelineEl);
    (detail.timeline || []).forEach((ev) => {
      const li = document.createElement("li");
      li.className = "px-3 py-2 text-xs flex items-start justify-between gap-2";

      const left = document.createElement("div");
      const typeBadge = document.createElement("span");
      typeBadge.className =
        "inline-block font-mono font-semibold text-slate-700 bg-slate-100 px-1.5 py-0.5 rounded mr-1.5";
      typeBadge.textContent = ev.event_type;

      const summarySpan = document.createElement("span");
      summarySpan.className = "text-slate-800";
      summarySpan.textContent = ev.summary;

      left.appendChild(typeBadge);
      left.appendChild(summarySpan);

      const right = document.createElement("span");
      right.className = "text-[11px] text-slate-400 whitespace-nowrap";
      right.textContent = formatTimestamp(ev.created_at);

      li.appendChild(left);
      li.appendChild(right);
      timelineEl.appendChild(li);
    });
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
    const detail = await apiFetch(
      "/api/ops/conversations/" + encodeURIComponent(conversationId)
    );
    renderDetail(detail);
  }

  async function loadAnalytics() {
    const data = await apiFetch("/api/ops/analytics");
    const scopeEl = el("analytics-data-scope");
    if (scopeEl) {
      scopeEl.textContent =
        (data.data_scope || "web_chat_only") +
        " — Ops metrics & analytics exclude /api/eval/* conversations everywhere";
    }

    const ue = data.unit_economics || {};
    const costPerRescued = Number(ue.cost_per_rescued_inr || 0);
    const totalCost = Number(ue.llm_list_price_cost_inr ?? ue.total_cost_inr ?? 0);
    const targetCost = Number(ue.target_cost_per_rescued_inr || 10);

    el("ue-cost-per-rescued").textContent = "₹" + costPerRescued.toFixed(4);
    const badge = el("ue-target-badge");
    if (costPerRescued <= targetCost) {
      badge.textContent = "≤ ₹" + targetCost + " Target";
      badge.className =
        "text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800";
    } else {
      badge.textContent = "> ₹" + targetCost + " Over";
      badge.className =
        "text-[10px] font-semibold px-2 py-0.5 rounded-full bg-amber-100 text-amber-800";
    }
    el("ue-cost-per-rescued-sub").textContent =
      "Free tier billed: ₹" +
      Number(ue.free_tier_cost_per_rescued_inr || 0).toFixed(2) +
      " • " +
      (ue.cost_per_rescued_note ||
        "LLM only; excludes hosting and messaging (₹10 target is all-in)");

    el("ue-total-cost").textContent = "₹" + totalCost.toFixed(4);
    el("ue-total-cost-sub").textContent =
      "Free tier billed: ₹" +
      Number(ue.free_tier_billed_inr || 0).toFixed(2) +
      " • " +
      String(ue.total_llm_calls || 0) +
      " LLM calls";

    el("ue-tokens").textContent = String(ue.total_tokens || 0);
    el("ue-tokens-sub").textContent =
      String(ue.total_prompt_tokens || 0) +
      " in / " +
      String(ue.total_completion_tokens || 0) +
      " out (candidates+thoughts) • " +
      String(ue.llm_failures || 0) +
      " llm_failures";

    el("ue-deterministic-pct").textContent =
      Number(ue.deterministic_resolution_pct || 0).toFixed(1) + "%";
    el("ue-deterministic-sub").textContent =
      "0 LlmUsageEvent resolved / resolved (" +
      String(ue.deterministic_resolved_conversations || 0) +
      " / " +
      String(ue.resolved_conversations || 0) +
      ")";

    const rtoAvoided = Number(ue.potential_rto_cost_avoided_inr || 0);
    el("ue-rto-avoided").textContent = "₹" + rtoAvoided.toFixed(2);
    el("ue-rto-avoided-sub").textContent =
      ue.potential_rto_cost_avoided_note ||
      "unverified: counts write-backs, not confirmed deliveries (₹175 midpoint)";

    const funnel = data.funnel || data.metrics || {};
    const funnelStrip = el("analytics-funnel-strip");
    clearChildren(funnelStrip);
    const totalShipments = Number(funnel.total_shipments || 0);
    const contacted = Number(funnel.contacted || 0);
    const funnelSteps = [
      { label: "Shipments", value: totalShipments, sub: "non-eval tenant" },
      {
        label: "Contacted",
        value: contacted,
        sub: String(contacted) + " / " + String(totalShipments) + " shipments",
      },
      {
        label: "Replied",
        value: Number(funnel.replied || 0),
        sub: String(funnel.replied || 0) + " / " + String(contacted) + " contacted",
      },
      {
        label: "Resolved",
        value: Number(funnel.resolved || 0),
        sub: "rescued + rto + opt-out",
      },
      {
        label: "Rescued",
        value: Number(funnel.rescued || 0),
        sub: Number(funnel.rescued_pct || 0).toFixed(1) + "% of contacted",
      },
      { label: "RTO Confirmed", value: Number(funnel.rto_confirmed || 0), sub: "writes" },
      { label: "Opted Out", value: Number(funnel.opted_out || 0), sub: "STOP" },
      { label: "Escalated Ops", value: Number(funnel.escalated_ops || 0), sub: "handoff" },
    ];
    funnelSteps.forEach((step) => {
      const card = document.createElement("div");
      card.className = "rounded-md border border-slate-200 bg-slate-50 p-2.5";
      const lbl = document.createElement("div");
      lbl.className = "text-[11px] uppercase tracking-wide text-slate-500 font-medium";
      lbl.textContent = step.label;
      const val = document.createElement("div");
      val.className = "text-lg font-bold text-slate-900 mt-0.5";
      val.textContent = String(step.value);
      const sub = document.createElement("div");
      sub.className = "text-[10px] text-slate-500 mt-0.5";
      sub.textContent = step.sub;
      card.appendChild(lbl);
      card.appendChild(val);
      card.appendChild(sub);
      funnelStrip.appendChild(card);
    });
    const funnelNote = el("funnel-summary-note");
    if (funnelNote) {
      funnelNote.textContent =
        "Median resolve: " + formatDuration(funnel.median_time_to_resolve_seconds);
    }

    const reasonBody = el("analytics-reason-body");
    clearChildren(reasonBody);
    const byReason = Array.isArray(data.by_reason) ? data.by_reason : [];
    if (byReason.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "px-3 py-4 text-center text-slate-400";
      td.textContent = "No shipment records ingested yet.";
      tr.appendChild(td);
      reasonBody.appendChild(tr);
    } else {
      byReason.forEach((row) => {
        const tr = document.createElement("tr");
        [
          row.reason_code,
          row.total,
          row.contacted,
          row.rescued,
          Number(row.rescued_pct || 0).toFixed(1) + "%",
          row.rto_confirmed,
          row.escalated_ops,
        ].forEach((val, idx) => {
          const td = document.createElement("td");
          td.className =
            "px-3 py-2 " + (idx === 0 ? "font-medium text-slate-800" : "text-slate-700");
          td.textContent = String(val ?? 0);
          tr.appendChild(td);
        });
        reasonBody.appendChild(tr);
      });
    }

    const langBody = el("analytics-lang-body");
    clearChildren(langBody);
    const byLang = Array.isArray(data.by_language) ? data.by_language : [];
    if (byLang.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "px-3 py-4 text-center text-slate-400";
      td.textContent = "No conversations recorded yet.";
      tr.appendChild(td);
      langBody.appendChild(tr);
    } else {
      byLang.forEach((row) => {
        const tr = document.createElement("tr");
        [
          row.language,
          row.total,
          row.rescued,
          Number(row.rescued_pct || 0).toFixed(1) + "%",
          row.human_takeover,
        ].forEach((val, idx) => {
          const td = document.createElement("td");
          td.className =
            "px-3 py-2 " + (idx === 0 ? "font-medium text-slate-800" : "text-slate-700");
          td.textContent = String(val ?? 0);
          tr.appendChild(td);
        });
        langBody.appendChild(tr);
      });
    }
  }

  async function loadSystemHealth() {
    const h = await apiFetch("/api/ops/system-health");
    el("health-db-backend").textContent = h.database ? h.database.backend : "unknown";
    const dbOk = Boolean(h.database && h.database.connected);
    el("health-db-connected").textContent = dbOk ? "Connected (OK)" : "Disconnected";
    el("health-db-connected").className =
      "font-semibold " + (dbOk ? "text-emerald-700" : "text-rose-700");

    el("health-tms-url").textContent = h.tms ? h.tms.base_url : "—";
    el("health-tms-key").textContent =
      h.tms && h.tms.api_key_configured ? "Configured" : "Not configured";
    el("health-poller").textContent = h.poller_enabled ? "Enabled" : "Disabled";

    el("health-llm-model").textContent = h.llm ? h.llm.model : "—";
    el("health-llm-key").textContent =
      h.llm && h.llm.api_key_configured ? "Configured" : "Fallback templates only";
    el("health-eval-hooks").textContent = h.eval_hooks_enabled ? "Enabled" : "Disabled";

    const webhookFull = window.location.origin + (h.webhook_path || "/api/webhooks/ndr");
    el("health-webhook-url").textContent = webhookFull;
    el("health-docs-link").href = h.openapi_docs_path || "/docs";
  }

  async function refreshActiveView() {
    try {
      const jobs = [loadMetrics()];
      if (activeNav === "queue") {
        jobs.push(loadQueue());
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
        (st.max_pages || 2) +
        ")...";
      return;
    }
    if (st.status === "completed") {
      const p = st.poll || {};
      const r = st.reminders || {};
      el("sync-status").textContent =
        "Sync complete: fetched " +
        (p.fetched ?? 0) +
        ", ingested " +
        (p.ingested ?? 0) +
        ", started " +
        (p.conversations_started ?? 0) +
        ", reminded " +
        (r.reminded ?? 0) +
        ", escalated " +
        (r.escalated ?? 0);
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
      const started = await apiFetch("/api/ops/poll", { method: "POST" });
      renderPollStatus(started);
      startPollWatcher();
    } catch (err) {
      if (err.status === 409) {
        el("sync-status").textContent = "A sync job is already running; tracking progress...";
        startPollWatcher();
      } else {
        showError(err.message);
        el("sync-status").textContent = "";
      }
    }
  });

  el("takeover-btn").addEventListener("click", async () => {
    if (!currentDetail) return;
    try {
      await apiFetch(
        "/api/ops/conversations/" +
          encodeURIComponent(currentDetail.conversation.id) +
          "/takeover",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: !currentDetail.conversation.human_takeover }),
        }
      );
      await refreshActiveView();
    } catch (err) {
      showError(err.message);
    }
  });

  el("reminder-btn").addEventListener("click", async () => {
    if (!currentDetail) return;
    try {
      await apiFetch(
        "/api/ops/conversations/" +
          encodeURIComponent(currentDetail.conversation.id) +
          "/reminder",
        { method: "POST" }
      );
      await refreshActiveView();
    } catch (err) {
      showError(err.message);
    }
  });

  el("ops-reply-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!currentDetail) return;
    const input = el("ops-reply-input");
    const text = input.value.trim();
    if (!text) return;
    try {
      await apiFetch(
        "/api/ops/conversations/" +
          encodeURIComponent(currentDetail.conversation.id) +
          "/reply",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: text }),
        }
      );
      input.value = "";
      await refreshActiveView();
    } catch (err) {
      showError(err.message);
    }
  });

  el("copy-webhook-btn").addEventListener("click", async () => {
    const val = el("health-webhook-url").textContent;
    if (navigator.clipboard && val) {
      try {
        await navigator.clipboard.writeText(val);
        el("copy-webhook-msg").textContent = "Copied!";
        setTimeout(() => {
          el("copy-webhook-msg").textContent = "";
        }, 2000);
      } catch (_err) {}
    }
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
