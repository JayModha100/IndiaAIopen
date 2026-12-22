(function () {
  "use strict";

  const TERMINAL_STATES = new Set(["resolved", "opted_out", "closed_abusive"]);
  const FAST_POLL_MS = 5000;
  const IDLE_BACKOFF_MS = 120000;
  const SLOW_POLL_MS = 30000;

  let activeConversationId = null;
  let activeConversationClosed = false;
  let lastActivityAt = Date.now();
  let lastMessageSignature = "";
  let pollTimer = null;

  const el = (id) => document.getElementById(id);

  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function formatTime(iso) {
    if (!iso) return "";
    try {
      return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch (_err) {
      return "";
    }
  }

  function isConversationTerminal(conversation) {
    if (!conversation) return false;
    if (conversation.opted_out) return true;
    return TERMINAL_STATES.has(conversation.state);
  }

  function stopPolling() {
    if (pollTimer !== null) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function scheduleNextPoll() {
    stopPolling();
    if (!activeConversationId || activeConversationClosed || document.hidden) {
      return;
    }
    const idleFor = Date.now() - lastActivityAt;
    const delay = idleFor >= IDLE_BACKOFF_MS ? SLOW_POLL_MS : FAST_POLL_MS;
    pollTimer = setTimeout(async () => {
      if (!activeConversationId || activeConversationClosed || document.hidden) {
        return;
      }
      try {
        await loadConversation(activeConversationId);
      } catch (_err) {}
      scheduleNextPoll();
    }, delay);
  }

  async function apiJson(url, options) {
    const resp = await fetch(
      url,
      Object.assign({ credentials: "same-origin" }, options || {})
    );
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || "Request failed (" + resp.status + ")");
    }
    return data;
  }

  function renderQuickReplies(chips, disabled) {
    const bar = el("quick-reply-bar");
    const actionsBox = el("quick-reply-actions");
    const stopBox = el("quick-reply-stop");
    clearChildren(actionsBox);
    clearChildren(stopBox);

    if (disabled || !Array.isArray(chips) || chips.length === 0) {
      bar.classList.add("hidden");
      return;
    }

    bar.classList.remove("hidden");
    chips.forEach((chip) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = chip.label;
      if (chip.kind === "stop") {
        btn.className = "chip-btn-stop";
        btn.addEventListener("click", () => sendMessageText(chip.text));
        stopBox.appendChild(btn);
      } else {
        btn.className =
          "chip-btn " + (chip.kind === "primary" ? "chip-btn-primary" : "");
        btn.addEventListener("click", () => sendMessageText(chip.text));
        actionsBox.appendChild(btn);
      }
    });
  }

  function showChatView(convId, shipment, conversation, messages, quickReplies) {
    activeConversationId = convId;
    el("start-panel").classList.add("hidden");
    el("chat-panel").classList.remove("hidden");
    el("new-demo-btn").classList.remove("hidden");

    const brand = (shipment && shipment.brand) || "Dellivery";
    const awb = (shipment && shipment.awb) || "";
    const status = (shipment && shipment.status) || (conversation && conversation.state) || "open";
    el("chat-subtitle").textContent = brand + (awb ? " • " + awb : "");

    // Order context card (strictly textContent)
    el("ctx-brand").textContent = brand;
    el("ctx-awb").textContent = awb;
    el("ctx-cod").textContent =
      shipment && shipment.cod_amount !== null && shipment.cod_amount !== undefined
        ? "COD ₹" + shipment.cod_amount + " • " + (shipment.reason_code || "")
        : (shipment && shipment.reason_code) || "";
    el("ctx-status").textContent = status;

    const msgList = Array.isArray(messages) ? messages : [];
    const signature = msgList.length + ":" + (msgList.length ? msgList[msgList.length - 1].id : "");
    if (signature !== lastMessageSignature) {
      lastMessageSignature = signature;
      lastActivityAt = Date.now();
    }

    const container = el("chat-messages");
    const shouldStickBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight < 60;
    clearChildren(container);

    msgList.forEach((msg) => {
      const isCustomer = msg.sender === "customer";
      const row = document.createElement("div");
      row.className = "flex " + (isCustomer ? "justify-end" : "justify-start");

      const bubble = document.createElement("div");
      bubble.className =
        "max-w-[82%] rounded-xl px-3.5 py-2 text-sm shadow-sm " +
        (isCustomer
          ? "bg-[#dcf8c6] text-slate-900 rounded-br-none"
          : "bg-white text-slate-900 rounded-bl-none");

      if (!isCustomer) {
        const label = document.createElement("div");
        label.className = "text-[10px] font-semibold uppercase text-emerald-800 mb-0.5";
        label.textContent =
          msg.sender === "human_ops" ? "Ops Specialist" : "Dellivery Assistant";
        bubble.appendChild(label);
      }

      const body = document.createElement("div");
      body.className = "whitespace-pre-wrap break-words";
      body.textContent = msg.text;

      const ts = document.createElement("div");
      ts.className = "text-[10px] text-slate-500 mt-1 text-right";
      ts.textContent = formatTime(msg.created_at);

      bubble.appendChild(body);
      bubble.appendChild(ts);
      row.appendChild(bubble);
      container.appendChild(row);
    });

    if (shouldStickBottom || msgList.length <= 2) {
      container.scrollTop = container.scrollHeight;
    }

    const state = conversation ? conversation.state : "opened";
    const optedOut = Boolean(conversation && conversation.opted_out);
    const takeover = Boolean(conversation && conversation.human_takeover);
    const awaitingOpsEscalation = state === "escalated_ops" && !takeover;
    const terminal = isConversationTerminal(conversation);
    activeConversationClosed = terminal;
    const inputDisabled = terminal || awaitingOpsEscalation;

    const notice = el("chat-status-notice");
    const input = el("chat-input");
    const sendBtn = el("chat-send-btn");

    if (optedOut) {
      notice.textContent = "You have opted out of notifications. Messaging is disabled.";
      notice.classList.remove("hidden");
      input.disabled = true;
      sendBtn.disabled = true;
      stopPolling();
    } else if (terminal) {
      notice.textContent = "This support session is closed (" + state + ").";
      notice.classList.remove("hidden");
      input.disabled = true;
      sendBtn.disabled = true;
      stopPolling();
    } else if (awaitingOpsEscalation) {
      notice.textContent = "Escalated to our operations team. Waiting for an ops specialist...";
      notice.classList.remove("hidden");
      input.disabled = true;
      sendBtn.disabled = true;
    } else {
      notice.classList.add("hidden");
      input.disabled = false;
      sendBtn.disabled = false;
    }

    renderQuickReplies(quickReplies, inputDisabled);
  }

  async function loadConversation(convId) {
    const data = await apiJson("/api/chat/" + encodeURIComponent(convId));
    showChatView(
      convId,
      data.shipment,
      data.conversation,
      data.messages,
      data.quick_replies
    );
  }

  async function sendMessageText(text) {
    const cleanText = (text || "").trim();
    if (!activeConversationId || !cleanText || activeConversationClosed) return;
    lastActivityAt = Date.now();
    try {
      await apiJson(
        "/api/chat/" + encodeURIComponent(activeConversationId) + "/messages",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: cleanText }),
        }
      );
      await loadConversation(activeConversationId);
      scheduleNextPoll();
    } catch (err) {
      el("chat-status-notice").textContent = err.message;
      el("chat-status-notice").classList.remove("hidden");
    }
  }

  el("start-demo-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const errEl = el("start-error");
    errEl.classList.add("hidden");
    try {
      const data = await apiJson("/api/chat/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          reason_code: el("demo-reason").value,
          language: el("demo-language").value,
          customer_name: el("demo-name").value.trim() || "Demo Customer",
        }),
      });
      const nextUrl = new URL(window.location.href);
      nextUrl.searchParams.set("conversation_id", data.conversation_id);
      window.history.replaceState({}, "", nextUrl.toString());
      lastActivityAt = Date.now();
      await loadConversation(data.conversation_id);
      scheduleNextPoll();
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  });

  el("chat-send-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = el("chat-input");
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    await sendMessageText(text);
  });

  el("new-demo-btn").addEventListener("click", () => {
    stopPolling();
    activeConversationId = null;
    activeConversationClosed = false;
    lastMessageSignature = "";
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.delete("conversation_id");
    window.history.replaceState({}, "", nextUrl.toString());
    el("chat-panel").classList.add("hidden");
    el("start-panel").classList.remove("hidden");
    el("new-demo-btn").classList.add("hidden");
    el("chat-subtitle").textContent = "WhatsApp Customer Support";
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopPolling();
    } else if (activeConversationId && !activeConversationClosed) {
      loadConversation(activeConversationId)
        .then(() => scheduleNextPoll())
        .catch(() => {});
    }
  });

  const params = new URLSearchParams(window.location.search);
  const initialConvId = params.get("conversation_id");
  if (initialConvId) {
    loadConversation(initialConvId)
      .then(() => scheduleNextPoll())
      .catch((err) => {
        const errEl = el("start-error");
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      });
  }
})();
