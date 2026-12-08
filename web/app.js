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
    page: "page",
    pages: "pages",
    helpful: "Was this helpful?",
    whatWrong: "What was wrong? (optional)",
    send: "Send",
    thanks: "Thank you for your feedback!",
    error: "Sorry, something went wrong. Please try again.",
    offline: "Cannot reach the server. Please check that it is running and try again.",
    examples: [
      "How do I control stem borer in rice?",
      "What are the symptoms of rice blast?",
      "My rice leaves are turning yellow-orange. What could it be?",
      "When should I spray for brown planthopper?",
    ],
  },
  hi: {
    title: "धान फसल सहायक",
    tagline: "धान के रोग और कीटों में मदद",
    newChat: "नई बातचीत",
    welcomeTitle: "अपनी धान की फसल के बारे में पूछें",
    welcomeText: "खेत में जो दिख रहा है वह बताएं, या धान के किसी रोग या कीट के प्रबंधन के बारे में पूछें। उत्तर भरोसेमंद धान फसल सुरक्षा गाइड से आते हैं।",
    placeholder: "अपना प्रश्न लिखें, जैसे: तना छेदक को कैसे नियंत्रित करें?",
    disclaimer: "छिड़काव से पहले हमेशा कीटनाशक का लेबल पढ़ें और अपने स्थानीय कृषि अधिकारी से सलाह लें।",
    sources: (n) => `स्रोत देखें (${n})`,
    page: "पृष्ठ",
    pages: "पृष्ठ",
    helpful: "क्या यह उत्तर उपयोगी था?",
    whatWrong: "क्या गलत था? (वैकल्पिक)",
    send: "भेजें",
    thanks: "आपकी प्रतिक्रिया के लिए धन्यवाद!",
    error: "क्षमा करें, कुछ गड़बड़ हो गई। कृपया फिर से कोशिश करें।",
    offline: "सर्वर से संपर्क नहीं हो पा रहा है। कृपया जांचें कि सर्वर चल रहा है और फिर से कोशिश करें।",
    examples: [
      "धान में तना छेदक को कैसे नियंत्रित करें?",
      "धान में ब्लास्ट रोग के लक्षण क्या हैं?",
      "मेरे धान के पत्ते पीले-नारंगी हो रहे हैं। इसका कारण क्या हो सकता है?",
      "भूरे फुदके के लिए छिड़काव कब करना चाहिए?",
    ],
  },
};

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
  t.examples.forEach((q) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "example";
    b.textContent = q;
    b.addEventListener("click", () => ask(q));
    els.examples.appendChild(b);
  });
}

document.querySelectorAll(".lang-switch button").forEach((b) => {
  b.addEventListener("click", () => {
    lang = b.dataset.lang;
    localStorage.setItem("lang", lang);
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
    box.appendChild(el("span", "fb-thanks", t.thanks));
  };

  up.addEventListener("click", () => send(true));
  down.addEventListener("click", () => {
    if (box.querySelector(".fb-comment")) return;
    down.classList.add("selected");
    const row = el("form", "fb-comment");
    const input = el("input");
    input.placeholder = t.whatWrong;
    input.maxLength = 500;
    const btn = el("button", "", t.send);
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
      body: JSON.stringify({ question, language: lang }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const resp = await r.json();

    bubble.innerHTML = "";
    const answer = el("div", "answer");
    answer.innerHTML = renderMarkdown(resp.answer || "");
    bubble.appendChild(answer);
    const sources = buildSources(resp.sources || [], t);
    if (sources) bubble.appendChild(sources);
    bubble.appendChild(buildFeedback(resp, t));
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
  els.welcome.hidden = false;
  els.input.focus();
});

applyLanguage();
els.input.focus();
