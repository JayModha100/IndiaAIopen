(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const start = el("start-demo-form");
  const input = el("chat-input");
  const chips = el("quick-reply-bar");
  const examples = {
    CUSTOMER_NOT_REACHABLE: ["When can I expect my parcel?", "Bhai mera parcel kab tak mil sakta hai?", "भाई मेरा पार्सल कब तक मिल सकता है?", "எனது பார்சல் எப்போது கிடைக்கும்?"],
    ADDRESS_ISSUE: ["Flat 302, Shanti Apartments, near SBI ATM, 400013", "Flat 302, Shanti Apartments, SBI ATM ke paas, 400013", "फ्लैट 302, शांति अपार्टमेंट, SBI ATM के पास, 400013", "Flat 302, Shanti Apartments, SBI ATM அருகில், 400013"],
    FUTURE_DELIVERY_REQUESTED: ["Can I choose another delivery date?", "Delivery kisi aur din ho sakti hai?", "क्या डिलीवरी किसी और दिन हो सकती है?", "வேறு நாளில் டெலிவரி செய்ய முடியுமா?"],
    COD_NOT_READY: ["Can I pay online?", "UPI se pay kar sakta hoon?", "मुझे ऑनलाइन भुगतान करना है", "ஆன்லைனில் செலுத்த விரும்புகிறேன்"],
    CUSTOMER_REFUSED: ["Please cancel and return it", "Order cancel karo", "कृपया ऑर्डर रद्द कीजिए", "ரத்து செய்யுங்கள்"]
  };
  const languages = ["en", "hinglish", "hi", "ta"];
  const confirmations = [["Yes", "No"], ["Haan", "Nahi"], ["हाँ", "नहीं"], ["ஆம்", "இல்லை"]];
  const TERMINAL_STATES = new Set(["resolved", "opted_out", "closed_abusive"]);
  const stateNames = { in_progress: "In progress", rto_confirmed: "Return confirmed", opted_out: "Opted out",
    rescued: "Rescued", closed_abusive: "Closed", escalated_ops: "With Ops", human_takeover: "With Ops" };
  let currentId = null;
  let revision = 0;
  let timer;
  let sending = false;
  let closed = false;
  let lastActivity = Date.now();
  let signature = "";

  function show(id, text) {
    el(id).textContent = text;
    el(id).hidden = !text;
  }

  function example() {
    el("example").textContent = "“" + examples[start.elements.reason.value][languages.indexOf(start.elements.language.value)] + "”";
  }
  start.addEventListener("change", example);
  example();

  async function request(url, body) {
    const response = await fetch(url, body ? {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    } : { cache: "no-store" });
    if (!response.ok) {
      const messages = {
        404: "This conversation is unavailable. Check the case link in the Ops queue.",
        409: "This shipment is unavailable. Please start another demo.",
        410: "This session expired. Start a new demo.",
        429: "Too many demos in a minute. Wait a minute and try again."
      };
      const error = new Error(messages[response.status] || "The sandbox is unavailable. Please try again.");
      error.status = response.status;
      throw error;
    }
    return response.json();
  }

  function path() { return "/api/chat/" + encodeURIComponent(currentId); }

  function showLookupError(message) {
    clearTimeout(timer);
    revision++;
    currentId = null;
    el("start-panel").hidden = el("chat-panel").hidden = el("new-demo-btn").hidden = el("voice-call-open-btn").hidden = true;
    el("opening").hidden = el("retry-chat").hidden = false;
    show("opening-message", message);
  }

  function rememberCase(id) {
    const url = new URL(location.href);
    if (id) url.searchParams.set("conversation_id", id);
    else url.searchParams.delete("conversation_id");
    history.replaceState({}, "", url);
  }

  function switchCase(id) {
    clearTimeout(timer);
    revision++;
    currentId = id;
    closed = false;
    signature = "";
    input.value = "";
    show("send-error", "");
    show("start-error", "");
    rememberCase(id);
    el("opening").hidden = true;
    el("start-panel").hidden = Boolean(id);
    el("chat-panel").hidden = el("new-demo-btn").hidden = el("voice-call-open-btn").hidden = !id;
  }

  function schedule() {
    clearTimeout(timer);
    if (!currentId || closed || sending || document.hidden) return;
    timer = setTimeout(refresh, Date.now() - lastActivity < 120000 ? 5000 : 30000);
  }

  function busy(on) {
    sending = on;
    input.disabled = el("chat-send-btn").disabled = on;
    el("new-demo-btn").disabled = on;
    chips.querySelectorAll("button").forEach(button => { button.disabled = on; });
  }

  function chip(label, text, kind) {
    const button = document.createElement("button");
    button.className = kind;
    button.textContent = label;
    button.addEventListener("click", () => send(text));
    chips.appendChild(button);
  }

  function render(data) {
    const { conversation: conv, shipment: ship, messages, last_classification: usage } = data;
    const demo = conv.channel === "demo";
    const status = ship.status || conv.state;
    const lang = Math.max(0, languages.indexOf(conv.language));
    const reason = Array.from(start.elements.reason).find(r => r.value === ship.reason_code);
    const title = reason?.parentElement.querySelector("span:last-child")?.firstChild.textContent;
    el("chat-subtitle").textContent = [demo ? "Sandbox" : "", title].filter(Boolean).join(" · ");
    el("ctx-brand").textContent = ship.brand;
    el("ctx-awb").textContent = ship.awb;
    el("ctx-cod").textContent = ship.payment_mode === "PREPAID" ? "Online payment selected"
      : [ship.payment_mode, ship.cod_amount == null ? "" : "₹" + ship.cod_amount].join(" ");
    el("ctx-status").textContent = stateNames[status] || status.replaceAll("_", " ");
    show("classification", usage ? "Last AI classification · " + usage.model + " · " + usage.tokens + " tokens" : "");

    const next = [conv.id, conv.state, messages.length, messages.at(-1)?.id, conv.opted_out, conv.human_takeover].join(":");
    if (signature === next) return;
    const thread = el("chat-messages");
    const follow = !signature || sending || thread.scrollHeight - thread.clientHeight - thread.scrollTop < 65;
    signature = next;
    lastActivity = Date.now();
    thread.replaceChildren();
    for (const msg of messages) {
      const bubble = document.createElement("div");
      bubble.className = msg.sender === "customer" ? "bubble customer" : "bubble";
      if (msg.sender !== "customer") {
        const sender = document.createElement("b");
        sender.textContent = msg.sender === "human_ops" ? "Ops specialist" : "Delivery assistant";
        bubble.appendChild(sender);
      }
      const body = document.createElement("div");
      body.textContent = msg.text;
      bubble.appendChild(body);
      if (msg.created_at) {
        const time = document.createElement("time");
        time.textContent = new Date(msg.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        bubble.appendChild(time);
      }
      thread.appendChild(bubble);
    }

    const stopped = conv.opted_out || status === "opted_out";
    const awaitingOpsEscalation = conv.state === "escalated_ops" && !conv.human_takeover;
    closed = stopped || TERMINAL_STATES.has(conv.state) || (demo && awaitingOpsEscalation);
    el("voice-call-open-btn").disabled = closed;
    el("chat-send-form").hidden = closed || awaitingOpsEscalation;
    el("again").hidden = !closed;
    show("chat-status-notice", stopped ? "Opted out. No more messages will be sent for this customer."
      : awaitingOpsEscalation ? (demo ? "This case needs human review. The demo ends here." : "Escalated to our operations team. Waiting for a specialist.") : closed ? "This conversation is closed."
      : conv.human_takeover ? "An Ops specialist has taken over." : "");
    chips.replaceChildren();
    if (!closed && !awaitingOpsEscalation && !conv.human_takeover) {
      if (conv.state === "awaiting_confirmation") {
        confirmations[lang].forEach(value => chip(value, value, "confirm"));
      } else {
        const sample = examples[ship.reason_code]?.[lang];
        if (demo && messages.length === 1 && sample) chip(sample, sample, "suggestion");
        for (const option of data.quick_replies || []) {
          if (option.kind !== "stop") chip(option.label, option.text, option.kind === "primary" ? "slot" : "action");
        }
      }
      chip("STOP", "STOP", "stop");
    }
    if (follow) thread.scrollTop = thread.scrollHeight;
  }

  async function refresh() {
    if (!currentId || closed || sending) return;
    const version = ++revision;
    try {
      const data = await request(path());
      if (version === revision) render(data);
    } catch (err) {
      if (version === revision && err.status === 404) {
        showLookupError(err.message);
      }
    } finally {
      if (version === revision) schedule();
    }
  }

  async function send(text) {
    if (!text.trim() || sending || closed || !currentId) return;
    clearTimeout(timer);
    revision++;
    busy(true);
    lastActivity = Date.now();
    show("send-error", "");
    show("chat-status-notice", "Waiting for a reply…");
    try {
      await request(path() + "/messages", { text: text.trim() });
      input.value = "";
      show("chat-status-notice", "");
      render(await request(path()));
    } catch (err) {
      show("chat-status-notice", "");
      if (err.status === 410 || err.status === 404) {
        closed = true;
        chips.replaceChildren();
        el("chat-send-form").hidden = true;
        el("again").hidden = false;
        show("send-error", err.message);
      } else {
        show("send-error", "Couldn’t verify your message. Check the conversation before trying again.");
      }
    } finally {
      busy(false);
      schedule();
    }
  }

  async function launch(id) {
    const button = el("start-btn");
    if (button.disabled) return;
    button.disabled = true;
    button.firstElementChild.textContent = id ? "Opening chat…" : "Creating shipment…";
    show("start-error", "");
    try {
      if (id === null) {
        const result = await request("/api/chat/start", {
          isolated_demo: true,
          reason_code: start.elements.reason.value,
          language: start.elements.language.value,
          customer_name: el("demo-name").value.trim() || "Asha"
        });
        id = result.conversation_id;
        if (!id) throw new Error("Missing conversation");
        rememberCase(id);
        el("start-panel").hidden = true;
      }
      el("opening").hidden = false;
      el("retry-chat").hidden = true;
      show("opening-message", "Opening conversation…");
      if (!id) throw new Error("Invalid conversation link");
      const data = await request("/api/chat/" + encodeURIComponent(id));
      if (data.conversation?.id !== id) throw new Error("Unexpected conversation");
      switchCase(id);
      render(data);
      window.scrollTo(0, 0);
      schedule();
    } catch (err) {
      if (id != null) {
        showLookupError(err.status === 404 ? err.message : "Couldn’t load this conversation. Please retry.");
        return;
      }
      switchCase(null);
      show("start-error", err.status ? err.message : "Couldn’t connect to the demo. Please try again.");
    } finally {
      button.disabled = false;
      button.firstElementChild.textContent = "Start chat";
    }
  }

  start.addEventListener("submit", event => { event.preventDefault(); launch(null); });
  el("chat-send-form").addEventListener("submit", event => { event.preventDefault(); send(input.value); });
  function reset() {
    switchCase(null);
    window.scrollTo(0, 0);
  }
  el("new-demo-btn").addEventListener("click", reset);
  el("again").addEventListener("click", reset);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearTimeout(timer);
    else refresh();
  });
  const linkedId = () => new URLSearchParams(location.search).get("conversation_id");
  el("retry-chat").addEventListener("click", () => launch(linkedId()));
  if (linkedId() !== null) launch(linkedId());
  else switchCase(null);

  // Outbound Voice Call IVR Modal
  const voiceModal = el("voice-modal");
  const voiceTranscript = el("voice-transcript");
  const voiceOptions = el("voice-options");
  const voiceMicBtn = el("voice-mic-btn");
  const voiceMuteBtn = el("voice-mute-btn");
  const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition || null;
  let voiceMuted = false;
  let voiceBusy = false;
  let voiceCompleted = false;
  let voiceLastSpoken = "";
  let voiceLastLang = "en-IN";
  let voiceRec = null;

  if (!SpeechRecognitionCtor) {
    voiceMicBtn.hidden = true;
  }

  function speakLine(text, bcp47Lang) {
    voiceLastSpoken = text || "";
    voiceLastLang = bcp47Lang || "en-IN";
    if (voiceMuted || !text || !("speechSynthesis" in window)) return;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = voiceLastLang;
      window.speechSynthesis.speak(utter);
    } catch {
      // Fallback cleanly to visual transcript when speech synthesis fails.
    }
  }

  function stopSpeechIO() {
    if ("speechSynthesis" in window) {
      try { window.speechSynthesis.cancel(); } catch {}
    }
    if (voiceRec) {
      try { voiceRec.abort(); } catch {}
      voiceRec = null;
      voiceMicBtn.textContent = "Speak";
    }
  }

  function addVoiceLine(role, text) {
    if (!text) return;
    const row = document.createElement("div");
    row.className = role === "user" ? "voice-line user" : "voice-line";
    const who = document.createElement("b");
    who.textContent = role === "user" ? "You" : "Voice IVR";
    const body = document.createElement("div");
    body.textContent = text;
    row.append(who, body);
    voiceTranscript.appendChild(row);
    voiceTranscript.scrollTop = voiceTranscript.scrollHeight;
  }

  function setVoiceBusy(on) {
    voiceBusy = on;
    voiceModal.querySelectorAll(".dtmf-btn").forEach(btn => { btn.disabled = on; });
    voiceMicBtn.disabled = on;
  }

  function renderVoiceTurn(data, userEcho) {
    if (userEcho) addVoiceLine("user", userEcho);
    addVoiceLine("agent", data.spoken_text);
    el("voice-meta").textContent = [data.bcp47_lang || "en-IN", data.call_status === "completed" ? "Completed" : "Connected"].join(" · ");
    voiceOptions.replaceChildren();
    for (const opt of data.menu_options || []) {
      const tag = document.createElement("span");
      tag.textContent = opt.dtmf + ": " + opt.label;
      voiceOptions.appendChild(tag);
    }
    const completed = data.call_status === "completed" || data.stage === "completed";
    voiceCompleted = completed;
    voiceModal.querySelectorAll(".dtmf-btn").forEach(btn => { btn.disabled = completed; });
    if (SpeechRecognitionCtor) voiceMicBtn.hidden = completed;
    speakLine(data.spoken_text, data.bcp47_lang);
  }

  async function syncMainChatAfterVoice() {
    if (!currentId) return;
    try {
      render(await request(path()));
    } catch {}
  }

  async function openVoiceCall() {
    if (!currentId || closed || voiceBusy) return;
    voiceCompleted = false;
    voiceTranscript.replaceChildren();
    voiceOptions.replaceChildren();
    show("voice-error", "");
    el("voice-meta").textContent = "Connecting…";
    if (SpeechRecognitionCtor) voiceMicBtn.hidden = false;
    setVoiceBusy(true);
    if (!voiceModal.open) voiceModal.showModal();
    try {
      const data = await request(path() + "/voice/start", {});
      renderVoiceTurn(data, "");
    } catch (err) {
      voiceCompleted = true;
      show("voice-error", err.status === 409 ? "This conversation cannot receive outbound voice calls." : err.message);
      el("voice-meta").textContent = "Unavailable";
      voiceModal.querySelectorAll(".dtmf-btn").forEach(btn => { btn.disabled = true; });
      voiceMicBtn.hidden = true;
    } finally {
      voiceBusy = false;
      voiceMicBtn.disabled = false;
    }
  }

  async function sendVoiceInput(payload, echo) {
    if (!currentId || voiceBusy || voiceCompleted) return;
    show("voice-error", "");
    setVoiceBusy(true);
    try {
      const data = await request(path() + "/voice/input", payload);
      renderVoiceTurn(data, echo);
      await syncMainChatAfterVoice();
    } catch (err) {
      show("voice-error", err.message || "Voice input failed.");
      voiceModal.querySelectorAll(".dtmf-btn").forEach(btn => { btn.disabled = voiceCompleted; });
    } finally {
      voiceBusy = false;
      voiceMicBtn.disabled = false;
    }
  }

  el("voice-call-open-btn").addEventListener("click", openVoiceCall);
  el("voice-replay-btn").addEventListener("click", () => speakLine(voiceLastSpoken, voiceLastLang));
  voiceMuteBtn.addEventListener("click", () => {
    voiceMuted = !voiceMuted;
    voiceMuteBtn.setAttribute("aria-pressed", String(voiceMuted));
    voiceMuteBtn.textContent = voiceMuted ? "Unmute" : "Mute";
    if (voiceMuted && "speechSynthesis" in window) {
      try { window.speechSynthesis.cancel(); } catch {}
    }
  });
  voiceModal.querySelectorAll(".dtmf-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      const digit = btn.dataset.dtmf;
      sendVoiceInput({ dtmf: digit }, "Pressed " + digit);
    });
  });
  voiceMicBtn.addEventListener("click", () => {
    if (!SpeechRecognitionCtor || voiceBusy) return;
    if (voiceRec) {
      stopSpeechIO();
      return;
    }
    const rec = new SpeechRecognitionCtor();
    voiceRec = rec;
    rec.lang = voiceLastLang || "en-IN";
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    voiceMicBtn.textContent = "Listening…";
    rec.onresult = event => {
      const transcript = event.results?.[0]?.[0]?.transcript?.trim();
      voiceRec = null;
      voiceMicBtn.textContent = "Speak";
      if (transcript) sendVoiceInput({ speech_text: transcript }, transcript);
    };
    rec.onerror = () => {
      voiceRec = null;
      voiceMicBtn.textContent = "Speak";
    };
    rec.onend = () => {
      voiceRec = null;
      voiceMicBtn.textContent = "Speak";
    };
    rec.start();
  });
  el("voice-end-btn").addEventListener("click", () => {
    stopSpeechIO();
    if (voiceModal.open) voiceModal.close();
    syncMainChatAfterVoice();
  });
  voiceModal.addEventListener("close", () => {
    stopSpeechIO();
    syncMainChatAfterVoice();
  });
})();
