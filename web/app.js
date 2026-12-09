// Farmer-facing chat page. Talks to the FastAPI endpoints /query and /feedback.

const TEXT = {
  en: {
    title: "Rice Crop Assistant",
    tagline: "Help with rice diseases and pests",
    newChat: "New chat",
    welcomeTitle: "Ask about your rice crop",
    welcomeText: "Describe what you see in your field, or ask how to manage a rice disease or pest. Answers come from trusted rice crop protection guides.",
    placeholder: "Type your question, e.g. How do I control stem borer?",
    disclaimer: "Always read the pesticide label and check with your local agriculture officer before spraying.",
    sources: (n) => `View sources (${n})`,
    translating: "",
    translateFailed: "",
    page: "page",
    pages: "pages",
    helpful: "Was this helpful?",
    whatWrong: "What was wrong? (optional)",
    send: "Send",
    thanks: "Thank you for your feedback!",
    error: "Sorry, something went wrong. Please try again.",
    offline: "Cannot reach the server. Please check that it is running and try again.",
  },
  hi: {
    title: "धान फसल सहायक",
    tagline: "धान के रोग और कीटों में मदद",
    newChat: "नई बातचीत",
    welcomeTitle: "अपनी धान की फसल के बारे में पूछें",
    welcomeText: "अपना प्रश्न अंग्रेज़ी में पूछें, उत्तर हिंदी में दिखाया जाएगा। उत्तर भरोसेमंद धान फसल सुरक्षा गाइड से आते हैं।",
    placeholder: "अपना प्रश्न अंग्रेज़ी में लिखें, जैसे: How do I control stem borer?",
    disclaimer: "छिड़काव से पहले हमेशा कीटनाशक का लेबल पढ़ें और अपने स्थानीय कृषि अधिकारी से सलाह लें।",
    sources: (n) => `स्रोत देखें (${n})`,
    translating: "हिंदी में अनुवाद हो रहा है…",
    translateFailed: "हिंदी अनुवाद नहीं हो सका, अंग्रेज़ी उत्तर दिखाया गया है।",
    page: "पृष्ठ",
    pages: "पृष्ठ",
    helpful: "क्या यह उत्तर उपयोगी था?",
    whatWrong: "क्या गलत था? (वैकल्पिक)",
    send: "भेजें",
    thanks: "आपकी प्रतिक्रिया के लिए धन्यवाद!",
    error: "क्षमा करें, कुछ गड़बड़ हो गई। कृपया फिर से कोशिश करें।",
    offline: "सर्वर से संपर्क नहीं हो पा रहा है। कृपया जांचें कि सर्वर चल रहा है और फिर से कोशिश करें।",
  },
};

// Questions are always asked in English; the हिंदी toggle translates the page and the answers.
const EXAMPLES = [
  "How do I control stem borer in rice?",
  "What are the symptoms of rice blast?",
  "My rice leaves are turning yellow-orange. What could it be?",
  "When should I spray for brown planthopper?",
];

const els = {
  chat: document.getElementById("chat"),
  welcome: document.getElementById("welcome"),
  examples: document.getElementById("examples"),
  messages: document.getElementById("messages"),
  form: document.getElementById("composer"),
  input: document.getElementById("question"),
  send: document.getElementById("send"),
  newChat: document.getElementById("new-chat"),
};

let lang = localStorage.getItem("lang") === "hi" ? "hi" : "en";
let busy = false;
const answers = [];   // one entry per bot answer: { resp, answerEl, bubble, hi }

// ── Language ─────────────────────────────────────────────────
function applyLanguage() {
  const t = TEXT[lang];
  document.documentElement.lang = lang;
  document.title = t.title;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t[el.dataset.i18n];
  });
  document.querySelectorAll(".lang-switch button").forEach((b) => {
    b.classList.toggle("active", b.dataset.lang === lang);
  });
  els.input.placeholder = t.placeholder;
  els.send.setAttribute("aria-label", t.send);

  els.examples.innerHTML = "";
  EXAMPLES.forEach((q) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "example";
    b.textContent = q;
    b.addEventListener("click", () => ask(q));
    els.examples.appendChild(b);
  });

  answers.forEach(refreshAnswer);
}

// Show one answer in the current language. Hindi is translated once and cached.
function refreshAnswer(entry) {
  const t = TEXT[lang];
  const note = entry.bubble.querySelector(".translate-note");
  if (note) note.remove();

  if (lang === "hi" && typeof entry.hi === "string") {
    entry.answerEl.innerHTML = renderMarkdown(entry.hi);
  } else {
    entry.answerEl.innerHTML = renderMarkdown(entry.resp.answer || "");
    if (lang === "hi") {
      const failed = entry.hi === false;
      entry.answerEl.after(el("div", "translate-note", failed ? t.translateFailed : t.translating));
      if (entry.hi === undefined) translateAnswer(entry);
    }
  }

  const oldSources = entry.bubble.querySelector(".sources");
  const newSources = buildSources(entry.resp.sources || [], t);
  if (oldSources && newSources) {
    newSources.open = oldSources.open;
    oldSources.replaceWith(newSources);
  }
  const fb = entry.bubble.querySelector(".feedback");
  fb.querySelector(".feedback-label").textContent = t.helpful;
  const thanks = fb.querySelector(".fb-thanks");
  if (thanks) thanks.textContent = t.thanks;
  const comment = fb.querySelector(".fb-comment");
  if (comment) {
    comment.querySelector("input").placeholder = t.whatWrong;
    comment.querySelector("button").textContent = t.send;
  }
}

async function translateAnswer(entry) {
  entry.hi = null;   // in progress
  try {
    const r = await fetch("/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: entry.resp.answer }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    entry.hi = (await r.json()).text;
  } catch (_) {
    entry.hi = false;   // failed; switching language again retries
  }
  if (lang === "hi") refreshAnswer(entry);
}

document.querySelectorAll(".lang-switch button").forEach((b) => {
  b.addEventListener("click", () => {
    lang = b.dataset.lang;
    localStorage.setItem("lang", lang);
    answers.forEach((a) => { if (a.hi === false) a.hi = undefined; });
    applyLanguage();
  });
});

// ── Small helpers ────────────────────────────────────────────
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal Markdown (bold, italic, headings, bullet and numbered lists).
// The text is HTML-escaped first, so nothing from the answer runs as HTML.
function renderMarkdown(md) {
  const inline = (s) => escapeHtml(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*(?!\*)/g, "$1<em>$2</em>");

  const out = [];
  let list = null;
  let para = [];
  const flushPara = () => { if (para.length) { out.push(`<p>${para.join("<br>")}</p>`); para = []; } };
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };

  for (const raw of md.split(/\r?\n/)) {
    const line = raw.trim();
    let m;
    if (!line) { flushPara(); closeList(); continue; }
    if ((m = line.match(/^#{1,6}\s+(.*)$/))) {
      flushPara(); closeList();
      out.push(`<h4>${inline(m[1])}</h4>`);
    } else if ((m = line.match(/^[-*•]\s+(.*)$/))) {
      flushPara();
      if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
      out.push(`<li>${inline(m[1])}</li>`);
    } else if ((m = line.match(/^\d+[.)]\s+(.*)$/))) {
      flushPara();
      if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
      out.push(`<li>${inline(m[1])}</li>`);
    } else {
      closeList();
      para.push(inline(line));
    }
  }
  flushPara(); closeList();
  return out.join("");
}

function scrollToBottom() {
  els.chat.scrollTop = els.chat.scrollHeight;
}

function addUserMessage(text) {
  const msg = el("div", "msg user");
  msg.appendChild(el("div", "bubble", text));
  els.messages.appendChild(msg);
}

function addBotShell() {
  const msg = el("div", "msg bot");
  msg.appendChild(el("span", "avatar", "🌾"));
  const bubble = el("div", "bubble");
  bubble.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
  msg.appendChild(bubble);
  els.messages.appendChild(msg);
  return { msg, bubble };
}

// ── Sources (one line per document + pages, scores are not shown) ──
function buildSources(sources, t) {
  const seen = new Set();
  const items = [];
  for (const s of sources) {
    const meta = s.metadata || {};
    const start = meta.page_start;
    const end = meta.page_end;
    let pages = "";
    if (start) pages = start === end || !end ? `${t.page} ${start}` : `${t.pages} ${start}–${end}`;
    const key = `${s.doc_id}|${pages}`;
    if (seen.has(key)) continue;
    seen.add(key);
    items.push({ name: meta.title || s.doc_id.replace(/\.(pdf|md|txt|docx|csv)$/i, ""), pages, meta });
  }
  if (!items.length) return null;

  const details = el("details", "sources");
  details.appendChild(el("summary", "", t.sources(items.length)));
  const ul = el("ul");
  for (const it of items) {
    const li = el("li");
    const name = el("div", "source-name");
    if (it.meta.source_url && /^https?:\/\//.test(it.meta.source_url)) {
      const a = el("a", "", it.name);
      a.href = it.meta.source_url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      name.appendChild(a);
    } else {
      name.textContent = it.name;
    }
    li.appendChild(name);
    const parts = [it.meta.section, it.pages, it.meta.publisher].filter(Boolean);
    if (parts.length) li.appendChild(el("div", "source-meta", parts.join(" · ")));
    ul.appendChild(li);
  }
  details.appendChild(ul);
  return details;
}

// ── Feedback (👍 / 👎, with an optional comment on 👎) ─────────
function buildFeedback(resp, t) {
  const box = el("div", "feedback");
  box.appendChild(el("span", "feedback-label", t.helpful));
  const up = el("button", "fb-btn", "👍");
  const down = el("button", "fb-btn", "👎");
  up.type = down.type = "button";
  box.append(up, down);

  const send = async (isPositive, comment = "") => {
    up.disabled = down.disabled = true;
    (isPositive ? up : down).classList.add("selected");
    try {
      await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query_log_id: resp.query_log_id,
          query: resp.query,
          answer: resp.answer,
          is_positive: isPositive,
          comment,
        }),
      });
    } catch (_) { /* feedback is best-effort */ }
    box.querySelector(".fb-comment")?.remove();
    box.appendChild(el("span", "fb-thanks", TEXT[lang].thanks));
  };

  up.addEventListener("click", () => send(true));
  down.addEventListener("click", () => {
    if (box.querySelector(".fb-comment")) return;
    down.classList.add("selected");
    const row = el("form", "fb-comment");
    const input = el("input");
    input.placeholder = TEXT[lang].whatWrong;
    input.maxLength = 500;
    const btn = el("button", "", TEXT[lang].send);
    btn.type = "submit";
    row.append(input, btn);
    row.addEventListener("submit", (e) => { e.preventDefault(); send(false, input.value.trim()); });
    box.appendChild(row);
    input.focus();
  });
  return box;
}

// ── Ask a question ───────────────────────────────────────────
async function ask(question) {
  question = question.trim();
  if (!question || busy) return;
  busy = true;
  els.send.disabled = true;
  els.welcome.hidden = true;
  els.input.value = "";
  autoGrow();

  const t = TEXT[lang];
  addUserMessage(question);
  const { msg, bubble } = addBotShell();
  scrollToBottom();

  try {
    const r = await fetch("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, language: "en" }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const resp = await r.json();

    bubble.innerHTML = "";
    const answerEl = el("div", "answer");
    bubble.appendChild(answerEl);
    const sources = buildSources(resp.sources || [], t);
    if (sources) bubble.appendChild(sources);
    bubble.appendChild(buildFeedback(resp, t));
    const entry = { resp, answerEl, bubble, hi: undefined };
    answers.push(entry);
    refreshAnswer(entry);
  } catch (err) {
    msg.classList.add("error");
    bubble.textContent = err instanceof TypeError ? t.offline : t.error;
  } finally {
    busy = false;
    els.send.disabled = false;
    els.input.focus();
    scrollToBottom();
  }
}

// ── Composer ─────────────────────────────────────────────────
function autoGrow() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 160)}px`;
}

els.input.addEventListener("input", autoGrow);
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    els.form.requestSubmit();
  }
});
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  ask(els.input.value);
});
els.newChat.addEventListener("click", () => {
  if (busy) return;
  els.messages.innerHTML = "";
  answers.length = 0;
  els.welcome.hidden = false;
  els.input.focus();
});

applyLanguage();
els.input.focus();