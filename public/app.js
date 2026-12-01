const EXAMPLES = [
  "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
  "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
  "How do I download a capital-gains statement?"
];

const messagesEl = document.getElementById("messages");
const statusEl = document.getElementById("status");
const form = document.getElementById("chatForm");
const input = document.getElementById("question");
const sendBtn = document.getElementById("sendBtn");

function esc(s="") { return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function setStatus(text) { statusEl.textContent = text; }

function addUser(text) {
  const el = document.createElement("div");
  el.className = "msg user";
  el.textContent = text;
  messagesEl.appendChild(el);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function answerCard(result) {
  const status = result.outcome || result.status || "ok";
  const refusal = ["rejected","not_found","error"].includes(status) || result.used_fallback;
  const badge = refusal ? '<span class="badge refusal">● Refusal / Redirect</span>' : '<span class="badge fact">● Verified Scheme Fact</span>';
  const citation = result.citation_url || "";
  const citePath = citation ? new URL(citation).pathname : "";
  const freshness = result.freshness_date ? `Last updated from sources: ${esc(result.freshness_date)}` : "";
  const meta = {
    query_id: result.query_id || result.trace_id,
    classification: result.classification,
    outcome: status,
    refusal_reason: result.refusal_reason,
    generation_mode: result.generation_mode,
    selected_chunk_ids: result.selected_chunk_ids || [],
    citation: citation || null,
    validation: result.validation || {passed: result.validation_passed, errors: result.validation_errors || []}
  };
  const answer = esc(result.answer || "").replace(/\n/g, "<br/>");
  const link = citation ? `<a href="${esc(citation)}" target="_blank" rel="noopener noreferrer">Open Page ↗</a>` : "";
  return `<div class="answer-card">${badge}<div>${answer}</div>
    <div class="citation"><div><div><b>Groww Mutual Funds</b></div><div class="curl">${esc(citePath)}</div></div>${link}</div>
    <div class="meta">Facts-only. No investment advice.</div>
    ${freshness ? `<div class="meta">${freshness}</div>` : ""}
    <details><summary>View grounding metadata</summary><pre>${esc(JSON.stringify(meta, null, 2))}</pre></details></div>`;
}

function addAssistant(result) {
  const el = document.createElement("div");
  el.className = "msg assistant";
  el.innerHTML = answerCard(result);
  messagesEl.appendChild(el);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function ask(question) {
  const q = question.trim();
  if (!q) return;
  addUser(q);
  input.value = "";
  sendBtn.disabled = true;
  setStatus("Verifying against approved sources...");
  try {
    const res = await fetch("/api/ask", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({question:q})});
    const raw = await res.text();
    let data = {};
    try { data = raw ? JSON.parse(raw) : {}; } catch { data = {detail: raw.slice(0, 300) || `HTTP ${res.status}`}; }
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    addAssistant(data);
    setStatus("Ready");
  } catch (err) {
    addAssistant({status:"error", outcome:"error", classification:"error", refusal_reason:String(err.message||err), answer:"I could not answer this question right now.", citation_url:"https://groww.in/mutual-funds/amc/hdfc-mutual-funds", freshness_date:"", validation:{passed:false, errors:[String(err.message||err)]}});
    setStatus("Error");
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => { e.preventDefault(); ask(input.value); });
document.getElementById("resetBtn").addEventListener("click", () => { messagesEl.innerHTML = ""; setStatus("Ready"); input.focus(); });
const dialog = document.getElementById("guidelines");
document.getElementById("guideBtn").addEventListener("click", () => dialog.showModal());
document.getElementById("closeGuide").addEventListener("click", () => dialog.close());

const examplesEl = document.getElementById("examples");
EXAMPLES.forEach(q => { const b=document.createElement("button"); b.type="button"; b.className="example"; b.textContent=q; b.onclick=()=>ask(q); examplesEl.appendChild(b); });

async function loadSources() {
  try {
    const res = await fetch("/api/sources");
    const data = await res.json();
    const urls = data.urls || [];
    document.getElementById("sourceCount").textContent = `${urls.length} Verified`;
    const root = document.getElementById("sources"); root.innerHTML = "";
    urls.forEach(url => {
      const active = url.includes("/amc/");
      const name = url.split("/").pop().replace(/-/g, " ").replace(/\b\w/g, m=>m.toUpperCase());
      const div = document.createElement("div");
      div.className = `source ${active?"active":""}`;
      div.innerHTML = `<div class="name">${esc(name)}</div><div class="url">${esc(url)}</div><div class="meta">${active?"AMC overview":"Scheme page"}</div>`;
      root.appendChild(div);
    });
  } catch {}
}

loadSources();
input.focus();
