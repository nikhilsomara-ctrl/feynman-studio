const state = {
  samples: [],
  activeId: null,
  title: "",
  subtitle: "",
  notes: "",
  chunks: [],
  concepts: [],
  retrievedIds: new Set(),
  retrievedMap: new Map(),
  history: [],
  starterAttempt: "",
  mode: "guided_demo",
  geminiServerConfigured: false,
  isBusy: false,
};

const el = {
  samplePills: document.getElementById("samplePills"),
  activeTitle: document.getElementById("activeTitle"),
  activeSubtitle: document.getElementById("activeSubtitle"),
  tabEvidence: document.getElementById("tabEvidence"),
  tabNotes: document.getElementById("tabNotes"),
  evidenceView: document.getElementById("evidenceView"),
  notesView: document.getElementById("notesView"),
  ragBannerText: document.getElementById("ragBannerText"),
  chunksList: document.getElementById("chunksList"),
  fullNotesText: document.getElementById("fullNotesText"),
  chatMessages: document.getElementById("chatMessages"),
  teachForm: document.getElementById("teachForm"),
  explanationInput: document.getElementById("explanationInput"),
  sendBtn: document.getElementById("sendBtn"),
  tryStarterBtn: document.getElementById("tryStarterBtn"),
  micBtn: document.getElementById("micBtn"),
  micLabel: document.getElementById("micLabel"),
  voiceStatus: document.getElementById("voiceStatus"),
  drillBtn: document.getElementById("drillBtn"),
  ringProgress: document.getElementById("ringProgress"),
  masteryPercent: document.getElementById("masteryPercent"),
  countSolid: document.getElementById("countSolid"),
  countShaky: document.getElementById("countShaky"),
  countUntouched: document.getElementById("countUntouched"),
  conceptList: document.getElementById("conceptList"),
  geminiStatusBtn: document.getElementById("geminiStatusBtn"),
  geminiStatusText: document.getElementById("geminiStatusText"),
  exportBtn: document.getElementById("exportBtn"),
  resetBtn: document.getElementById("resetBtn"),
  openUploadBtn: document.getElementById("openUploadBtn"),
  uploadModal: document.getElementById("uploadModal"),
  customTitleInput: document.getElementById("customTitleInput"),
  fileUploadInput: document.getElementById("fileUploadInput"),
  customNotesInput: document.getElementById("customNotesInput"),
  uploadError: document.getElementById("uploadError"),
  ingestBtn: document.getElementById("ingestBtn"),
  geminiModal: document.getElementById("geminiModal"),
  geminiKeyInput: document.getElementById("geminiKeyInput"),
  saveGeminiKeyBtn: document.getElementById("saveGeminiKeyBtn"),
  clearGeminiKeyBtn: document.getElementById("clearGeminiKeyBtn"),
};

function getSessionGeminiKey() {
  return sessionStorage.getItem("feynman_gemini_key") || "";
}

function buildHeaders(extra = {}) {
  const headers = { ...extra };
  const key = getSessionGeminiKey();
  if (key) {
    headers["x-gemini-key"] = key;
  }
  return headers;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function formatInlineMarkdown(text) {
  return escapeHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code class="mono-inline">$1</code>');
}

function updateGeminiStatusUI(mode, serverConfigured) {
  state.mode = mode;
  if (typeof serverConfigured === "boolean") {
    state.geminiServerConfigured = serverConfigured;
  }
  const hasSessionKey = Boolean(getSessionGeminiKey());
  const isLive = mode === "gemini_live" || state.geminiServerConfigured || hasSessionKey;

  el.geminiStatusBtn.classList.toggle("live", isLive);
  el.geminiStatusText.textContent = isLive ? "Gemini Live" : "Guided RAG Demo";
}

function renderSamplePills() {
  el.samplePills.innerHTML = "";
  state.samples.forEach((pack) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `topic-pill ${state.activeId === pack.id ? "active" : ""}`;
    btn.textContent = pack.title;
    btn.addEventListener("click", () => loadSamplePack(pack.id));
    el.samplePills.appendChild(btn);
  });
}

function renderChunks() {
  el.chunksList.innerHTML = "";
  const ordered = [...state.chunks].sort((a, b) => {
    const aHit = state.retrievedIds.has(a.id) ? 1 : 0;
    const bHit = state.retrievedIds.has(b.id) ? 1 : 0;
    return bHit - aHit;
  });

  ordered.forEach((chunk) => {
    const hit = state.retrievedMap.get(chunk.id);
    const card = document.createElement("article");
    card.className = `chunk-card ${hit ? "retrieved" : ""}`;
    card.id = `chunk-${chunk.id}`;

    const scoreHtml = hit
      ? `<span class="chunk-score">score ${hit.score}</span>`
      : "";
    const termsHtml =
      hit && hit.matched_terms && hit.matched_terms.length
        ? `<div class="chunk-terms">${hit.matched_terms
            .map((t) => `<span class="term-chip">${escapeHtml(t)}</span>`)
            .join("")}</div>`
        : "";

    card.innerHTML = `
      <div class="chunk-top">
        <span class="chunk-id">${escapeHtml(chunk.id)}</span>
        ${scoreHtml}
      </div>
      <div class="chunk-section">${escapeHtml(chunk.section)}</div>
      <p class="chunk-text">${formatInlineMarkdown(chunk.text)}</p>
      ${termsHtml}
    `;
    el.chunksList.appendChild(card);
  });

  if (state.retrievedIds.size > 0) {
    el.ragBannerText.textContent = `Highlighting ${state.retrievedIds.size} retrieved source passages Maya verified against.`;
  } else {
    el.ragBannerText.textContent = "Explain a concept to see which passages Maya checks against.";
  }
}

function focusSourceChunk(sourceId) {
  el.tabEvidence.click();
  const node = document.getElementById(`chunk-${sourceId}`);
  if (node) {
    node.scrollIntoView({ behavior: "smooth", block: "nearest" });
    node.style.boxShadow = "0 0 0 2px var(--accent)";
    setTimeout(() => {
      node.style.boxShadow = "";
    }, 1400);
  }
}

function renderConcepts() {
  const total = state.concepts.length || 1;
  const solidCount = state.concepts.filter((c) => c.status === "solid").length;
  const shakyCount = state.concepts.filter((c) => c.status === "shaky").length;
  const untouchedCount = state.concepts.length - solidCount - shakyCount;
  const pct = Math.round((solidCount / total) * 100);

  const circumference = 226.19;
  const offset = circumference - (pct / 100) * circumference;
  el.ringProgress.style.strokeDashoffset = offset.toFixed(2);
  el.masteryPercent.textContent = `${pct}%`;
  el.countSolid.textContent = `${solidCount} Solid`;
  el.countShaky.textContent = `${shakyCount} Shaky`;
  el.countUntouched.textContent = `${untouchedCount} Remaining`;

  el.conceptList.innerHTML = "";
  state.concepts.forEach((concept) => {
    const card = document.createElement("div");
    card.className = `concept-card ${concept.status}`;
    card.title = "Click to practice explaining this concept";
    card.innerHTML = `
      <div class="concept-top">
        <span class="concept-title">${escapeHtml(concept.title)}</span>
        <span class="concept-badge ${concept.status}">${escapeHtml(concept.status)}</span>
      </div>
      <p class="concept-note">${escapeHtml(concept.note || concept.summary || "")}</p>
      <div class="confidence-bar">
        <div class="confidence-fill" style="width: ${Math.max(0, Math.min(100, concept.confidence || 0))}%"></div>
      </div>
    `;
    card.addEventListener("click", () => {
      el.explanationInput.value = `Let me explain ${concept.title}: `;
      el.explanationInput.focus();
    });
    el.conceptList.appendChild(card);
  });
}

function formatCitations(text) {
  return escapeHtml(text).replace(/\[(S\d+)\]/g, (_, sid) => {
    return `<button type="button" class="cite-pill" data-cite="${sid}">[${sid}]</button>`;
  });
}

function appendWelcomeMessage() {
  el.chatMessages.innerHTML = "";
  const msg = document.createElement("div");
  msg.className = "msg msg-maya";
  msg.innerHTML = `
    <p class="maya-lead">
      Hey! I've loaded <strong>${escapeHtml(state.title)}</strong> into your study desk (${state.chunks.length} source passages ready).
      Forget reading passively — explain the main idea to me like I missed class today, even if it's rough around the edges.
    </p>
    <div class="coach-block block-question">
      <div class="coach-block-title">Start here</div>
      Walk me through how the core mechanism works in plain words — or hit the starter button below to test how I catch a subtle mistake.
    </div>
  `;
  el.chatMessages.appendChild(msg);
}

function appendUserMessage(text) {
  const msg = document.createElement("div");
  msg.className = "msg msg-user";
  msg.textContent = text;
  el.chatMessages.appendChild(msg);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

function appendTypingIndicator() {
  const msg = document.createElement("div");
  msg.id = "typingIndicator";
  msg.className = "msg msg-maya";
  msg.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
  el.chatMessages.appendChild(msg);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

function removeTypingIndicator() {
  const node = document.getElementById("typingIndicator");
  if (node) node.remove();
}

function appendMayaFeedback(data) {
  const msg = document.createElement("div");
  msg.className = "msg msg-maya";

  const nailedHtml =
    data.what_you_nailed && data.what_you_nailed.length
      ? `<div class="coach-block block-nailed">
          <div class="coach-block-title">What clicked</div>
          <ul>${data.what_you_nailed.map((item) => `<li>${formatCitations(item)}</li>`).join("")}</ul>
        </div>`
      : "";

  const catchHtml = data.gentle_correction
    ? `<div class="coach-block block-catch">
        <div class="coach-block-title">Gentle catch from your notes</div>
        ${formatCitations(data.gentle_correction)}
      </div>`
    : "";

  const questionHtml = data.follow_up_question
    ? `<div class="coach-block block-question">
        <div class="coach-block-title">Next question</div>
        ${formatCitations(data.follow_up_question)}
      </div>`
    : "";

  const cites = (data.retrieved_sources || [])
    .map((s) => `<button type="button" class="cite-pill" data-cite="${escapeHtml(s.id)}">[${escapeHtml(s.id)}]</button>`)
    .join("");

  const modeLabel = data.mode === "gemini_live" ? "Gemini Live + RAG" : "Guided RAG Demo";

  msg.innerHTML = `
    <p class="maya-lead">${formatCitations(data.coach_reply)}</p>
    ${nailedHtml}
    ${catchHtml}
    ${questionHtml}
    <div class="msg-meta">
      <span>${modeLabel}</span>
      ${cites ? `<span>• Checked:</span> ${cites}` : ""}
    </div>
  `;

  msg.querySelectorAll("[data-cite]").forEach((btn) => {
    btn.addEventListener("click", () => focusSourceChunk(btn.dataset.cite));
  });

  el.chatMessages.appendChild(msg);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

function appendDrillCard(drill) {
  const msg = document.createElement("div");
  msg.className = "msg msg-maya";
  msg.innerHTML = `
    <div class="coach-block block-drill">
      <div class="coach-block-title">1-Minute Recall Drill • ${escapeHtml(drill.concept_title)}</div>
      <strong>${escapeHtml(drill.question)}</strong>
      <div style="margin-top:6px; font-size:12px; opacity:0.85;">Hint: ${escapeHtml(drill.hint || "Explain the why, not just the label.")}</div>
    </div>
    <div class="msg-meta">
      <span>Target source:</span>
      <button type="button" class="cite-pill" data-cite="${escapeHtml(drill.source_id)}">[${escapeHtml(drill.source_id)}]</button>
    </div>
  `;
  msg.querySelectorAll("[data-cite]").forEach((btn) => {
    btn.addEventListener("click", () => focusSourceChunk(btn.dataset.cite));
  });
  el.chatMessages.appendChild(msg);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
  el.explanationInput.focus();
}

function applyStudySession({ id, title, subtitle, notes, chunks, concepts, starterAttempt }) {
  state.activeId = id;
  state.title = title;
  state.subtitle = subtitle;
  state.notes = notes;
  state.chunks = chunks;
  state.concepts = concepts.map((c) => ({ ...c }));
  state.retrievedIds = new Set();
  state.retrievedMap = new Map();
  state.history = [];
  state.starterAttempt = starterAttempt || "";

  el.activeTitle.textContent = title;
  el.activeSubtitle.textContent = subtitle || `${chunks.length} source chunks indexed`;
  el.fullNotesText.textContent = notes;
  el.tryStarterBtn.classList.toggle("hidden", !state.starterAttempt);

  renderSamplePills();
  renderChunks();
  renderConcepts();
  appendWelcomeMessage();
}

function loadSamplePack(packId) {
  const pack = state.samples.find((p) => p.id === packId);
  if (!pack) return;
  applyStudySession({
    id: pack.id,
    title: pack.title,
    subtitle: pack.subtitle,
    notes: pack.notes,
    chunks: pack.chunks,
    concepts: pack.concepts,
    starterAttempt: pack.starter_attempt,
  });
}

async function init() {
  try {
    const res = await fetch("/api/samples", { headers: buildHeaders() });
    const data = await res.json();
    state.samples = data.samples || [];
    updateGeminiStatusUI(data.mode, data.gemini_configured);
    if (state.samples.length > 0) {
      loadSamplePack(state.samples[0].id);
    }
  } catch (err) {
    el.activeTitle.textContent = "Could not connect to backend";
    el.activeSubtitle.textContent = String(err);
  }
}

async function submitTeachBack(text) {
  const cleaned = text.trim();
  if (!cleaned || state.isBusy) return;

  state.isBusy = true;
  el.sendBtn.disabled = true;
  el.explanationInput.value = "";
  appendUserMessage(cleaned);
  state.history.push({ role: "user", text: cleaned });
  appendTypingIndicator();

  try {
    const res = await fetch("/api/teach", {
      method: "POST",
      headers: buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        explanation: cleaned,
        notes: state.notes,
        concepts: state.concepts,
        history: state.history,
      }),
    });
    const data = await res.json();
    removeTypingIndicator();

    if (!res.ok) {
      throw new Error(data.detail || "Failed to evaluate explanation.");
    }

    updateGeminiStatusUI(data.mode, state.geminiServerConfigured);

    if (Array.isArray(data.concept_updates)) {
      const map = new Map(data.concept_updates.map((u) => [u.id, u]));
      state.concepts = state.concepts.map((c) => {
        const upd = map.get(c.id);
        return upd ? { ...c, ...upd } : c;
      });
    }

    state.retrievedIds = new Set((data.retrieved_sources || []).map((s) => s.id));
    state.retrievedMap = new Map((data.retrieved_sources || []).map((s) => [s.id, s]));

    state.history.push({ role: "maya", text: `${data.coach_reply} ${data.follow_up_question || ""}` });

    renderChunks();
    renderConcepts();
    appendMayaFeedback(data);
  } catch (err) {
    removeTypingIndicator();
    appendMayaFeedback({
      coach_reply: `Oops — I hit a snag checking that (${err.message}). Try again in a moment!`,
      what_you_nailed: [],
      gentle_correction: null,
      follow_up_question: null,
      retrieved_sources: [],
      mode: state.mode,
    });
  } finally {
    state.isBusy = false;
    el.sendBtn.disabled = false;
  }
}

// Event Listeners
el.teachForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitTeachBack(el.explanationInput.value);
});

el.explanationInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    submitTeachBack(el.explanationInput.value);
  }
});

el.tryStarterBtn.addEventListener("click", () => {
  if (!state.starterAttempt) return;
  el.explanationInput.value = state.starterAttempt;
  el.explanationInput.focus();
});

el.tabEvidence.addEventListener("click", () => {
  el.tabEvidence.classList.add("active");
  el.tabNotes.classList.remove("active");
  el.evidenceView.classList.remove("hidden");
  el.notesView.classList.add("hidden");
});

el.tabNotes.addEventListener("click", () => {
  el.tabNotes.classList.add("active");
  el.tabEvidence.classList.remove("active");
  el.notesView.classList.remove("hidden");
  el.evidenceView.classList.add("hidden");
});

el.drillBtn.addEventListener("click", async () => {
  if (state.isBusy || !state.notes) return;
  state.isBusy = true;
  appendTypingIndicator();
  try {
    const res = await fetch("/api/drill", {
      method: "POST",
      headers: buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ notes: state.notes, concepts: state.concepts }),
    });
    const drill = await res.json();
    removeTypingIndicator();
    if (Array.isArray(drill.retrieved_sources)) {
      state.retrievedIds = new Set(drill.retrieved_sources.map((s) => s.id));
      state.retrievedMap = new Map(drill.retrieved_sources.map((s) => [s.id, s]));
      renderChunks();
    }
    appendDrillCard(drill);
  } catch (err) {
    removeTypingIndicator();
  } finally {
    state.isBusy = false;
  }
});

el.resetBtn.addEventListener("click", () => {
  if (state.activeId) {
    loadSamplePack(state.activeId);
  } else {
    state.concepts = state.concepts.map((c) => ({
      ...c,
      status: "untouched",
      confidence: 0,
      note: "Not explained yet — teach this in your own words.",
    }));
    state.retrievedIds = new Set();
    state.retrievedMap = new Map();
    state.history = [];
    renderChunks();
    renderConcepts();
    appendWelcomeMessage();
  }
});

el.exportBtn.addEventListener("click", () => {
  const lines = [
    `# Feynman Study Recap — ${state.title}`,
    "",
    "## Concept Mastery",
    ...state.concepts.map(
      (c) => `- **${c.title}** (${c.status.toUpperCase()}, ${c.confidence}%): ${c.note}`
    ),
    "",
    "## Teach-Back Transcript",
    ...state.history.map((h) => `**${h.role === "user" ? "You" : "Maya"}:** ${h.text}`),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${(state.title || "feynman-recap").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.md`;
  a.click();
  URL.revokeObjectURL(url);
});

// Web Speech API Voice Dictation
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let isListening = false;

if (SpeechRecognition) {
  recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";

  let baseText = "";
  recognition.onstart = () => {
    isListening = true;
    baseText = el.explanationInput.value.trim();
    el.micBtn.classList.add("listening");
    el.micLabel.textContent = "Stop";
    el.voiceStatus.classList.remove("hidden");
  };

  recognition.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i++) {
      transcript += event.results[i][0].transcript;
    }
    el.explanationInput.value = baseText ? `${baseText} ${transcript}` : transcript;
  };

  recognition.onend = () => {
    isListening = false;
    el.micBtn.classList.remove("listening");
    el.micLabel.textContent = "Speak";
    el.voiceStatus.classList.add("hidden");
  };

  el.micBtn.addEventListener("click", () => {
    if (isListening) {
      recognition.stop();
    } else {
      recognition.start();
    }
  });
} else {
  el.micBtn.title = "Voice dictation works in Chrome/Edge; type your explanation directly.";
  el.micBtn.addEventListener("click", () => {
    el.voiceStatus.textContent = "Voice mic unavailable in this browser — type below!";
    el.voiceStatus.classList.remove("hidden");
    setTimeout(() => el.voiceStatus.classList.add("hidden"), 2500);
  });
}

// Modals
function openModal(modal) {
  modal.classList.remove("hidden");
}
function closeModal(modal) {
  modal.classList.add("hidden");
}

document.querySelectorAll("[data-close]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = document.getElementById(btn.dataset.close);
    if (target) closeModal(target);
  });
});

el.openUploadBtn.addEventListener("click", () => {
  el.uploadError.classList.add("hidden");
  openModal(el.uploadModal);
});

el.ingestBtn.addEventListener("click", async () => {
  el.uploadError.classList.add("hidden");
  const file = el.fileUploadInput.files && el.fileUploadInput.files[0];
  const title = el.customTitleInput.value.trim();
  const pasted = el.customNotesInput.value.trim();

  el.ingestBtn.disabled = true;
  el.ingestBtn.textContent = "Building...";

  try {
    let data;
    if (file) {
      const form = new FormData();
      form.append("file", file);
      form.append("title", title);
      const res = await fetch("/api/upload", {
        method: "POST",
        headers: buildHeaders(),
        body: form,
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
    } else {
      if (pasted.length < 20) {
        throw new Error("Please paste at least a short paragraph of study notes or choose a file.");
      }
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: buildHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ title: title || "Custom Study Notes", notes: pasted }),
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not ingest notes");
    }

    updateGeminiStatusUI(data.mode, state.geminiServerConfigured);
    applyStudySession({
      id: `custom-${Date.now()}`,
      title: data.title,
      subtitle: "Your uploaded study material",
      notes: data.notes || pasted,
      chunks: data.chunks,
      concepts: data.concepts,
      starterAttempt: "",
    });
    el.fileUploadInput.value = "";
    el.customNotesInput.value = "";
    el.customTitleInput.value = "";
    closeModal(el.uploadModal);
  } catch (err) {
    el.uploadError.textContent = err.message;
    el.uploadError.classList.remove("hidden");
  } finally {
    el.ingestBtn.disabled = false;
    el.ingestBtn.textContent = "Build Study Map";
  }
});

el.geminiStatusBtn.addEventListener("click", () => {
  el.geminiKeyInput.value = getSessionGeminiKey();
  openModal(el.geminiModal);
});

el.saveGeminiKeyBtn.addEventListener("click", async () => {
  const val = el.geminiKeyInput.value.trim();
  if (val) {
    sessionStorage.setItem("feynman_gemini_key", val);
  }
  const res = await fetch("/api/health", { headers: buildHeaders() });
  const data = await res.json();
  updateGeminiStatusUI(data.mode, data.gemini_configured);
  closeModal(el.geminiModal);
});

el.clearGeminiKeyBtn.addEventListener("click", async () => {
  sessionStorage.removeItem("feynman_gemini_key");
  el.geminiKeyInput.value = "";
  const res = await fetch("/api/health");
  const data = await res.json();
  updateGeminiStatusUI(data.mode, data.gemini_configured);
  closeModal(el.geminiModal);
});

init();
