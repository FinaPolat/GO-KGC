"""Generate the Anchor Review page: a single HTML file for reviewing and fixing
anchor annotations produced by add_anchor_spans.py.

    python build_review_page.py [annotated.jsonl] [-o anchor_review.html]

With an annotated file, its records are embedded and the page opens with them
(filter: records that need review and are not decided yet). Without one, the
page opens empty and you load a file with "Open annotated file" or drag and drop.

Open the HTML file in any browser; nothing is uploaded. "Save reviewed file"
downloads <name>_reviewed.jsonl with updated spans, rebuilt anchors and a
"review" field (decision, note, original_status) on reviewed records.
Decisions are also kept in the browser's local storage as a backup.
"""
import argparse
import json
from pathlib import Path

TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anchor Review</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet">
<style>
/* Layout: fixed header with counts, record list on the left, one record on the right.
   Role colors carry meaning: subject = blue, relation = amber, object = green. */
:root {
  --bg: #f4f5f7;
  --panel: #ffffff;
  --ink: #1b2230;
  --muted: #5d6677;
  --line: #dde1e8;
  --accent: #2d4f9e;
  --subj: #2f6fd6;  --subj-tint: #d9e6fb;
  --rel: #b9770e;   --rel-tint: #fbedd2;
  --obj: #1d8a5a;   --obj-tint: #d5f0e2;
  --ok: #1d8a5a;  --warn: #b9770e;  --bad: #c0392b;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace;
  --font-text: "Source Serif 4", Georgia, "Times New Roman", serif;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #12161d; --panel: #1a2029; --ink: #e6e9ef; --muted: #9aa3b2; --line: #2c3441;
    --accent: #8fb0ff;
    --subj: #79a8ff; --subj-tint: #213659;
    --rel: #e6b04f;  --rel-tint: #4a3714;
    --obj: #5fd29b;  --obj-tint: #173d2c;
    --ok: #5fd29b; --warn: #e6b04f; --bad: #ff7b6b;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #12161d; --panel: #1a2029; --ink: #e6e9ef; --muted: #9aa3b2; --line: #2c3441;
  --accent: #8fb0ff;
  --subj: #79a8ff; --subj-tint: #213659;
  --rel: #e6b04f;  --rel-tint: #4a3714;
  --obj: #5fd29b;  --obj-tint: #173d2c;
  --ok: #5fd29b; --warn: #e6b04f; --bad: #ff7b6b;
  color-scheme: dark;
}

* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { background: var(--bg); color: var(--ink); font: 14px/1.45 var(--font-body);
       display: grid; grid-template-rows: auto 1fr; }
button, input, select, textarea { font: inherit; color: inherit; }
button { cursor: pointer; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

/* header */
header { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; padding: 10px 16px;
         background: var(--panel); border-bottom: 1px solid var(--line); }
header h1 { font-size: 16px; font-weight: 600; margin: 0; text-wrap: balance; }
.file { display: flex; align-items: center; gap: 8px; color: var(--muted); min-width: 0; }
.file b { color: var(--ink); font-weight: 500; overflow-wrap: anywhere; }
.example-tag { font-size: 12px; padding: 1px 8px; border-radius: 999px; background: var(--rel-tint); color: var(--ink); }
.counts { display: flex; gap: 14px; font-variant-numeric: tabular-nums; color: var(--muted); }
.counts span b { color: var(--ink); font-weight: 600; }
.progress { flex: 1 1 160px; min-width: 120px; height: 6px; border-radius: 3px; background: var(--line); overflow: hidden; }
.progress i { display: block; height: 100%; background: var(--accent); width: 0; }
.actions { display: flex; gap: 8px; margin-left: auto; }
.btn { border: 1px solid var(--line); background: var(--panel); padding: 6px 12px; border-radius: 6px; }
.btn:hover { border-color: var(--accent); }
.btn.primary { background: var(--accent); border-color: var(--accent); color: var(--panel); }
.btn[hidden] { display: none; }
#fileInput { display: none; }

/* main layout */
main { display: grid; grid-template-columns: 300px 1fr; min-height: 0; }
aside { border-right: 1px solid var(--line); background: var(--panel); display: grid;
        grid-template-rows: auto 1fr; min-height: 0; }
.filters { display: grid; gap: 8px; padding: 12px; border-bottom: 1px solid var(--line); }
.filters label { font-size: 12px; color: var(--muted); display: grid; gap: 3px; }
.filters select, .filters input { border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px; background: var(--bg); width: 100%; }
.list { overflow-y: auto; }
.item { display: grid; grid-template-columns: 8px 1fr auto; gap: 8px; align-items: center; width: 100%;
        text-align: left; padding: 8px 12px; border: 0; border-bottom: 1px solid var(--line); background: none; }
.item:hover { background: var(--bg); }
.item.active { background: var(--subj-tint); }
.item .dot { width: 8px; height: 8px; border-radius: 50%; }
.dot.review { background: var(--warn); }  .dot.accepted { background: var(--ok); }
.item .name { font-family: var(--font-mono); font-size: 12px; overflow-wrap: anywhere; }
.item .text { grid-column: 2 / 4; color: var(--muted); font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.decision { font-size: 11px; padding: 1px 7px; border-radius: 999px; border: 1px solid currentColor; }
.decision.accepted { color: var(--ok); } .decision.fixed { color: var(--accent); } .decision.rejected { color: var(--bad); }
.empty-list { padding: 16px; color: var(--muted); }

/* record */
section.record { overflow-y: auto; padding: 20px 24px 40px; display: grid; gap: 18px; align-content: start; }
.rec-head { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: baseline; }
.rec-head h2 { margin: 0; font: 600 15px var(--font-mono); overflow-wrap: anywhere; }
.rec-head .meta { color: var(--muted); }
.pill { font-size: 12px; padding: 2px 9px; border-radius: 999px; font-weight: 500; }
.pill.review { background: var(--rel-tint); color: var(--warn); }
.pill.accepted { background: var(--obj-tint); color: var(--ok); }
.issues { margin: 0; padding: 10px 14px; border-left: 3px solid var(--warn); background: var(--panel);
          border-radius: 0 6px 6px 0; display: grid; gap: 4px; list-style: none; }
.issues li { font-family: var(--font-mono); font-size: 12px; overflow-wrap: anywhere; }

.sentence-box { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; }
.sentence-box.editing { border-color: var(--accent); box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent) 20%, transparent); }
.sentence { font: 21px/1.9 var(--font-text); max-width: 70ch; white-space: pre-wrap; overflow-wrap: anywhere; }
.seg { border-radius: 2px; }
.seg.dim-subj { box-shadow: inset 0 -2px 0 color-mix(in srgb, var(--subj) 45%, transparent); }
.seg.dim-rel  { box-shadow: inset 0 -2px 0 color-mix(in srgb, var(--rel) 45%, transparent); }
.seg.dim-obj  { box-shadow: inset 0 -2px 0 color-mix(in srgb, var(--obj) 45%, transparent); }
.seg.r-rel  { background: var(--rel-tint); box-shadow: inset 0 -3px 0 var(--rel); }
.seg.r-subj { background: var(--subj-tint); }
.seg.r-obj  { background: var(--obj-tint); }
.seg.r-subj.r-rel, .seg.r-obj.r-rel { box-shadow: inset 0 -3px 0 var(--rel); }
.hint { margin: 10px 0 0; color: var(--muted); font-size: 13px; }
.sentence-box.editing .hint { color: var(--accent); font-weight: 500; }
.ruler { margin-top: 6px; font: 11px var(--font-mono); color: var(--muted); }

.triplets { display: grid; gap: 12px; }
.trip { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; display: grid; gap: 8px; }
.trip.focus { border-color: var(--accent); }
.trip-head { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: baseline; cursor: pointer; }
.trip-head .n { font: 600 12px var(--font-mono); color: var(--muted); }
.trip-head .triple { font-weight: 500; overflow-wrap: anywhere; }
.cue { font-size: 11px; color: var(--muted); border: 1px solid var(--line); border-radius: 999px; padding: 0 7px; }
.edited-tag { font-size: 11px; color: var(--accent); border: 1px solid var(--accent); border-radius: 999px; padding: 0 7px; }
.rows { display: grid; grid-template-columns: 82px minmax(0, 1fr) minmax(0, 1.3fr) auto; gap: 6px 12px; align-items: center; }
.rows .role { font-size: 12px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
.rows .role::before { content: ""; width: 10px; height: 10px; border-radius: 2px; background: var(--c); }
.rows .gold { overflow-wrap: anywhere; }
.rows .gold small { color: var(--muted); }
.rows .anchor { font-family: var(--font-mono); font-size: 12.5px; overflow-wrap: anywhere; }
.rows .anchor .none { color: var(--bad); font-family: var(--font-body); }
.rows .anchor .sp { color: var(--muted); margin-left: 6px; font-variant-numeric: tabular-nums; }
.rows .btns { display: flex; gap: 4px; }
.mini { border: 1px solid var(--line); background: var(--bg); border-radius: 5px; padding: 2px 8px; font-size: 12px; }
.mini:hover { border-color: var(--accent); }
.mini.on { background: var(--accent); color: var(--panel); border-color: var(--accent); }

.decide { position: sticky; bottom: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
          padding: 12px 14px; display: grid; grid-template-columns: auto 1fr auto; gap: 10px 14px; align-items: center; }
.decide .choice { display: flex; gap: 6px; flex-wrap: wrap; }
.decide .choice button { border: 1px solid var(--line); background: var(--bg); padding: 6px 12px; border-radius: 6px; }
.decide .choice button.sel-accepted { background: var(--ok); border-color: var(--ok); color: var(--panel); }
.decide .choice button.sel-rejected { background: var(--bad); border-color: var(--bad); color: var(--panel); }
.decide textarea { width: 100%; min-height: 36px; resize: vertical; border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; background: var(--bg); }
.decide .nav { display: flex; gap: 6px; }
kbd { font: 11px var(--font-mono); border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; color: var(--muted); }
.keys { grid-column: 1 / -1; color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 4px 14px; }

.toast { position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%); background: var(--ink); color: var(--bg);
         padding: 8px 14px; border-radius: 6px; font-size: 13px; opacity: 0; pointer-events: none; transition: opacity .2s; max-width: calc(100% - 32px); }
.toast.show { opacity: 1; }
.drop { position: fixed; inset: 0; background: color-mix(in srgb, var(--accent) 18%, transparent); border: 3px dashed var(--accent);
        display: none; place-items: center; font-size: 18px; font-weight: 600; color: var(--accent); z-index: 10; }
.drop.show { display: grid; }
@media (prefers-reduced-motion: reduce) { .toast { transition: none; } }

@media (max-width: 760px) {
  main { grid-template-columns: 1fr; grid-template-rows: 40vh 1fr; }
  aside { border-right: 0; border-bottom: 1px solid var(--line); }
  .rows { grid-template-columns: 70px 1fr; }
  .rows .anchor, .rows .btns { grid-column: 2; }
  .decide { grid-template-columns: 1fr; }
  section.record { padding: 16px; }
}
</style>
</head>
<body>
<header>
  <h1>Anchor Review</h1>
  <div class="file"><span>File:</span> <b id="fileName"></b> <span class="example-tag" id="exampleTag">example data</span></div>
  <div class="counts" id="counts"></div>
  <div class="progress" title="Records with a decision"><i id="progressBar"></i></div>
  <div class="actions">
    <input type="file" id="fileInput" accept=".jsonl,.json,.txt">
    <button class="btn" id="openBtn" type="button">Open annotated file</button>
    <button class="btn" id="copyBtn" type="button">Copy reviewed JSONL</button>
    <button class="btn primary" id="saveBtn" type="button">Save reviewed file</button>
  </div>
</header>
<main>
  <aside>
    <div class="filters">
      <label for="fStatus">Show
        <select id="fStatus">
          <option value="todo">Needs review, not decided yet</option>
          <option value="review">Needs review (all)</option>
          <option value="accepted">Auto-accepted</option>
          <option value="decided">Decided by me</option>
          <option value="all">All records</option>
        </select>
      </label>
      <label for="fIssue">Issue
        <select id="fIssue"><option value="">Any issue</option></select>
      </label>
      <label for="fSource">Source file
        <select id="fSource"><option value="">All files</option></select>
      </label>
      <label for="fSearch">Search index or sentence
        <input id="fSearch" type="search" placeholder="e.g. Airport or Belgium">
      </label>
    </div>
    <div class="list" id="list"></div>
  </aside>
  <section class="record" id="record"></section>
</main>
<div class="toast" id="toast" role="status"></div>
<div class="drop" id="drop">Drop the annotated .jsonl file</div>

<script>
const EMBED = __EMBED__;  // {fileName, example, records}
const ROLES = ["subject", "relation", "object"];
const ROLE_LABEL = { subject: "Subject", relation: "Relation", object: "Object" };
const ROLE_VAR = { subject: "--subj", relation: "--rel", object: "--obj" };
const ROLE_CLS = { subject: "subj", relation: "rel", object: "obj" };

const S = {
  fileName: "", example: false,
  records: [], reviews: {},             // reviews[index] = {decision, note, edits: {t: {role: spans}}}
  view: [], pos: 0, focus: 0, editing: null,
  filters: { status: "todo", issue: "", source: "", search: "" },
};
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------- storage (per viewer, best effort) ----------
const storeKey = () => `anchor-review:${S.fileName}:${S.records.length}`;
function saveLocal() { if (S.example) return; try { localStorage.setItem(storeKey(), JSON.stringify(S.reviews)); } catch (e) {} }
function loadLocal() { try { return JSON.parse(localStorage.getItem(storeKey()) || "null"); } catch (e) { return null; } }

// ---------- data helpers ----------
function issueKind(s) {
  return s.replace(/^t\d+:\s*/, "").replace(/'[^']*'|"[^"]*"/g, "…").split(":")[0].trim();
}
function review(rec) { return S.reviews[rec.index] || (S.reviews[rec.index] = { decision: null, note: "", edits: {} }); }
function spansOf(rec, t, role) {
  const e = S.reviews[rec.index]?.edits?.[t]?.[role];
  return e !== undefined ? e : (rec.triplets[t][`${role}_grounding`].span || []);
}
function anchorText(text, spans) { return spans.length ? spans.map(([s, e]) => text.slice(s, e)).join(" ... ") : null; }
function isEdited(rec) { const e = S.reviews[rec.index]?.edits || {}; return Object.values(e).some((r) => Object.keys(r).length); }
function decisionLabel(rec) {
  const d = S.reviews[rec.index]?.decision;
  if (d === "accepted" && isEdited(rec)) return "fixed";
  return d;
}
function relationCue(text, rel, ent) {
  if (!rel.length) return null;
  const a = anchorText(text, rel);
  const structural = !/[\p{L}\p{N}]/u.test(a) || ["'s", "’s"].includes(a.trim()) ||
    rel.some(([s1, e1]) => ent.some(([s2, e2]) => s1 < e2 && s2 < e1));
  return structural ? "structural" : "lexical";
}

// ---------- loading ----------
function setRecords(records, fileName, example) {
  // tolerate missing groundings and spans like [null] (anchor not found in the text)
  const validSpan = (x) => Array.isArray(x) && x.length === 2 && Number.isInteger(x[0]) && Number.isInteger(x[1]);
  records.forEach((r) => r.triplets.forEach((t) => ROLES.forEach((role) => {
    const key = `${role}_grounding`;
    const g = t[key] || (t[key] = { anchor_text: null, anchor_type: role === "relation" ? "relation" : "entity" });
    g.span = Array.isArray(g.span) ? g.span.filter(validSpan) : [];
  })));
  S.records = records; S.fileName = fileName; S.example = example;
  S.reviews = {};
  records.forEach((r) => { if (r.review) S.reviews[r.index] = { decision: r.review.decision === "fixed" ? "accepted" : r.review.decision, note: r.review.note || "", edits: {} }; });
  const stored = example ? null : loadLocal();
  if (stored) Object.assign(S.reviews, stored);
  const issues = new Map(), sources = new Set();
  records.forEach((r) => { (r.issues || []).forEach((i) => issues.set(issueKind(i), (issues.get(issueKind(i)) || 0) + 1)); if (r.source_file) sources.add(r.source_file); });
  $("fIssue").innerHTML = `<option value="">Any issue</option>` +
    [...issues].sort((a, b) => b[1] - a[1]).map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${n})</option>`).join("");
  $("fSource").innerHTML = `<option value="">All files</option>` + [...sources].sort().map((s) => `<option>${esc(s)}</option>`).join("");
  S.filters.issue = ""; S.filters.source = "";
  $("fileName").textContent = fileName || "none";
  $("exampleTag").hidden = !example;
  S.pos = 0; S.focus = 0; S.editing = null;
  applyFilters();
  if (!S.view.length && records.length) {   // nothing left to review: show everything
    S.filters.status = "all"; $("fStatus").value = "all"; applyFilters();
  }
  if (stored) toast(`Restored ${Object.keys(stored).length} decisions saved in this browser`);
}
function parseJsonl(text) {
  const t = text.trim();
  if (t.startsWith("[")) return JSON.parse(t);
  return t.split(/\r?\n/).filter((l) => l.trim()).map((l, i) => {
    try { return JSON.parse(l); } catch (e) { throw new Error(`line ${i + 1} is not valid JSON`); }
  });
}
function openFile(file) {
  file.text().then((txt) => {
    let recs;
    try { recs = parseJsonl(txt); } catch (e) { toast(`Could not read ${file.name}: ${e.message}`); return; }
    recs = recs.filter((r) => r && r.index !== undefined && typeof r.input_text === "string" && Array.isArray(r.triplets));
    if (!recs.length) { toast(`${file.name} has no annotated records (needs index, input_text and triplets)`); return; }
    recs.forEach((r) => { if (typeof r.triplets === "string") r.triplets = JSON.parse(r.triplets); });
    setRecords(recs, file.name, false);
    toast(`Loaded ${recs.length} records from ${file.name}`);
  });
}

// ---------- filtering ----------
function applyFilters(keepCurrent) {
  const cur = S.view[S.pos];
  const f = S.filters, q = f.search.trim().toLowerCase();
  S.view = S.records.filter((r) => {
    const d = S.reviews[r.index]?.decision;
    if (f.status === "todo" && (r.status !== "review" || d)) return false;
    if (f.status === "review" && r.status !== "review") return false;
    if (f.status === "accepted" && r.status !== "accepted") return false;
    if (f.status === "decided" && !d) return false;
    if (f.issue && !(r.issues || []).some((i) => issueKind(i) === f.issue)) return false;
    if (f.source && r.source_file !== f.source) return false;
    if (q && !(String(r.index).toLowerCase().includes(q) || r.input_text.toLowerCase().includes(q))) return false;
    return true;
  });
  if (keepCurrent && cur) { const i = S.view.indexOf(cur); S.pos = i >= 0 ? i : Math.min(S.pos, S.view.length - 1); }
  else S.pos = 0;
  if (S.pos < 0) S.pos = 0;
  S.focus = 0; S.editing = null;
  renderAll();
}

// ---------- rendering ----------
function renderAll() { renderCounts(); renderList(); renderRecord(); }

function renderCounts() {
  const n = S.records.length, rev = S.records.filter((r) => r.status === "review").length;
  const dec = S.records.filter((r) => S.reviews[r.index]?.decision);
  const rejected = dec.filter((r) => S.reviews[r.index].decision === "rejected").length;
  const fixed = dec.filter((r) => decisionLabel(r) === "fixed").length;
  const todo = S.records.filter((r) => r.status === "review" && !S.reviews[r.index]?.decision).length;
  $("counts").innerHTML = `<span><b>${n}</b> records</span><span><b>${rev}</b> need review</span>` +
    `<span><b>${todo}</b> to do</span><span><b>${fixed}</b> fixed</span><span><b>${rejected}</b> rejected</span>`;
  $("progressBar").style.width = rev ? `${100 * (rev - todo) / rev}%` : "100%";
}

function renderList() {
  const el = $("list");
  if (!S.view.length) { el.innerHTML = `<div class="empty-list">No records match these filters.</div>`; return; }
  el.innerHTML = S.view.map((r, i) => {
    const d = decisionLabel(r);
    return `<button class="item${i === S.pos ? " active" : ""}" data-i="${i}" type="button">
      <span class="dot ${r.status}"></span><span class="name">${esc(r.index)}</span>
      ${d ? `<span class="decision ${d}">${d}</span>` : "<span></span>"}
      <span class="text">${esc(r.input_text)}</span></button>`;
  }).join("");
  el.querySelector(".item.active")?.scrollIntoView({ block: "nearest" });
}

function sentenceHtml(rec) {
  const text = rec.input_text, marks = [];
  rec.triplets.forEach((_, t) => ROLES.forEach((role) => spansOf(rec, t, role).forEach(([s, e]) => marks.push({ s, e, t, role }))));
  const cuts = new Set([0, text.length]);
  marks.forEach((m) => { cuts.add(m.s); cuts.add(m.e); });
  const pts = [...cuts].sort((a, b) => a - b);
  let html = "";
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    if (a === b) continue;
    const cls = new Set(), tips = [];
    marks.filter((m) => m.s <= a && b <= m.e).forEach((m) => {
      cls.add(m.t === S.focus ? `r-${ROLE_CLS[m.role]}` : `dim-${ROLE_CLS[m.role]}`);
      tips.push(`T${m.t + 1} ${m.role} [${m.s}, ${m.e})`);
    });
    html += `<span class="seg ${[...cls].join(" ")}" data-start="${a}"${tips.length ? ` title="${esc(tips.join("\n"))}"` : ""}>${esc(text.slice(a, b))}</span>`;
  }
  return html;
}

function renderRecord() {
  const el = $("record");
  const rec = S.view[S.pos];
  if (!S.records.length) {
    el.innerHTML = `<p class="hint">No records loaded. Click <b>Open annotated file</b> or drop an <code>*_annotated.jsonl</code> file onto the page.</p>`;
    return;
  }
  if (!rec) {
    el.innerHTML = `<p class="hint">Nothing to show. Change the filters on the left${S.filters.status === "todo" ? ", or you have reviewed every flagged record" : ""}.</p>`;
    return;
  }
  const rv = S.reviews[rec.index] || {};
  const text = rec.input_text;
  const ed = S.editing;
  const trips = rec.triplets.map((t, i) => {
    const rows = ROLES.map((role) => {
      const sp = spansOf(rec, i, role);
      const at = anchorText(text, sp);
      const gold = role === "relation" ? esc(t.relation) : `${esc(t[role])} <small>${esc(t[`${role}_type`])}</small>`;
      const on = ed && ed.t === i && ed.role === role;
      return `<div class="role" style="--c: var(${ROLE_VAR[role]})">${ROLE_LABEL[role]}</div>
        <div class="gold">${gold}</div>
        <div class="anchor">${at === null ? `<span class="none">no anchor</span>` : `${esc(at)}<span class="sp">${sp.map(([s, e]) => `[${s}, ${e})`).join(" ")}</span>`}</div>
        <div class="btns">
          <button class="mini${on && ed.mode === "set" ? " on" : ""}" data-act="set" data-t="${i}" data-role="${role}" type="button" title="Select new words in the sentence">Reselect</button>
          ${role === "relation" ? `<button class="mini${on && ed.mode === "add" ? " on" : ""}" data-act="add" data-t="${i}" data-role="${role}" type="button" title="Add a second piece of a split relation">+ piece</button>` : ""}
          ${S.reviews[rec.index]?.edits?.[i]?.[role] !== undefined ? `<button class="mini" data-act="undo" data-t="${i}" data-role="${role}" type="button">Undo</button>` : ""}
        </div>`;
    }).join("");
    const ent = [...spansOf(rec, i, "subject"), ...spansOf(rec, i, "object")];
    const cue = relationCue(text, spansOf(rec, i, "relation"), ent);
    const edited = Object.keys(S.reviews[rec.index]?.edits?.[i] || {}).length > 0;
    return `<div class="trip${i === S.focus ? " focus" : ""}" data-t="${i}">
      <div class="trip-head" data-focus="${i}"><span class="n">T${i + 1}</span>
        <span class="triple">(${esc(t.subject)}, ${esc(t.relation)}, ${esc(t.object)})</span>
        ${cue ? `<span class="cue">${cue} relation</span>` : ""}${edited ? `<span class="edited-tag">edited</span>` : ""}</div>
      <div class="rows">${rows}</div></div>`;
  }).join("");
  const d = rv.decision;
  el.innerHTML = `
    <div class="rec-head"><h2>${esc(rec.index)}</h2>
      <span class="pill ${rec.status}">${rec.status === "review" ? "needs review" : "auto-accepted"}</span>
      <span class="meta">${esc(rec.source_file || "")} · ${S.pos + 1} of ${S.view.length}</span></div>
    ${(rec.issues || []).length ? `<ul class="issues">${rec.issues.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>` : ""}
    <div class="sentence-box${ed ? " editing" : ""}">
      <div class="sentence" id="sentence">${sentenceHtml(rec)}</div>
      <div class="ruler">${text.length} characters · hover a highlight for its span</div>
      <p class="hint">${ed ? `Select the words for <b>${ROLE_LABEL[ed.role].toLowerCase()}</b> of T${ed.t + 1}${ed.mode === "add" ? " (second piece)" : ""} in the sentence. <kbd>Esc</kbd> cancels.`
        : `Highlighted: T${S.focus + 1}. Blue = subject, amber = relation, green = object. Other triplets are underlined.`}</p>
    </div>
    <div class="triplets">${trips}</div>
    <div class="decide">
      <div class="choice">
        <button type="button" data-decide="accepted" class="${d === "accepted" ? "sel-accepted" : ""}">${isEdited(rec) ? "Accept with fixes" : "Accept"}</button>
        <button type="button" data-decide="rejected" class="${d === "rejected" ? "sel-rejected" : ""}">Reject</button>
        ${d ? `<button type="button" data-decide="">Clear decision</button>` : ""}
      </div>
      <textarea id="note" placeholder="Note (optional)">${esc(rv.note || "")}</textarea>
      <div class="nav"><button class="btn" type="button" data-nav="-1">Previous</button><button class="btn" type="button" data-nav="1">Next</button></div>
      <div class="keys"><span><kbd>A</kbd> accept + next</span><span><kbd>R</kbd> reject + next</span><span><kbd>J</kbd>/<kbd>K</kbd> next/previous</span>
        <span><kbd>1</kbd>–<kbd>9</kbd> highlight triplet</span><span><kbd>S</kbd>/<kbd>P</kbd>/<kbd>O</kbd> reselect subject/relation/object</span></div>
    </div>`;
}

// ---------- actions ----------
function go(delta) {
  if (!S.view.length) return;
  S.pos = Math.max(0, Math.min(S.view.length - 1, S.pos + delta));
  S.focus = 0; S.editing = null; renderAll();
}
function decide(value, advance) {
  const rec = S.view[S.pos]; if (!rec) return;
  review(rec).decision = value || null;
  saveLocal();
  if (S.filters.status === "todo" && value) {           // record leaves the to-do list
    S.view.splice(S.pos, 1);
    if (S.pos >= S.view.length) S.pos = Math.max(0, S.view.length - 1);
    S.focus = 0; S.editing = null; renderAll();
  } else if (advance) { go(1); } else renderAll();
}
function setSpan(rec, t, role, span, mode) {
  const rv = review(rec);
  rv.edits[t] = rv.edits[t] || {};
  const prev = spansOf(rec, t, role);
  let next = mode === "add" ? [...prev, span] : [span];
  next = next.sort((a, b) => a[0] - b[0]).slice(0, 2);
  rv.edits[t][role] = next;
  saveLocal();
}
function undoSpan(rec, t, role) {
  const e = S.reviews[rec.index]?.edits?.[t];
  if (e) { delete e[role]; saveLocal(); }
}
function selectionOffsets() {
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
  const box = $("sentence"), range = sel.getRangeAt(0);
  if (!box.contains(range.startContainer) || !box.contains(range.endContainer)) return null;
  const pos = (node, off) => {
    if (node.nodeType === 3) return Number(node.parentElement.closest(".seg").dataset.start) + off;
    const child = node.childNodes[off];
    if (child) return Number((child.nodeType === 3 ? child.parentElement : child).closest(".seg")?.dataset.start ?? 0);
    return $("sentence").textContent.length;
  };
  let s = pos(range.startContainer, range.startOffset), e = pos(range.endContainer, range.endOffset);
  const text = S.view[S.pos].input_text;
  while (s < e && /\s/.test(text[s])) s++;
  while (e > s && /\s/.test(text[e - 1])) e--;
  return s < e ? [s, e] : null;
}

// ---------- events ----------
$("openBtn").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) openFile(e.target.files[0]); e.target.value = ""; });
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; $("drop").classList.add("show"); });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop").classList.remove("show"); } });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; $("drop").classList.remove("show"); if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]); });

$("fStatus").addEventListener("change", (e) => { S.filters.status = e.target.value; applyFilters(); });
$("fIssue").addEventListener("change", (e) => { S.filters.issue = e.target.value; applyFilters(); });
$("fSource").addEventListener("change", (e) => { S.filters.source = e.target.value; applyFilters(); });
$("fSearch").addEventListener("input", (e) => { S.filters.search = e.target.value; applyFilters(); });
$("list").addEventListener("click", (e) => {
  const b = e.target.closest(".item"); if (!b) return;
  S.pos = Number(b.dataset.i); S.focus = 0; S.editing = null; renderAll();
});
$("record").addEventListener("click", (e) => {
  const rec = S.view[S.pos]; if (!rec) return;
  const t = e.target;
  const head = t.closest("[data-focus]");
  if (head) { S.focus = Number(head.dataset.focus); renderRecord(); return; }
  const act = t.closest("[data-act]");
  if (act) {
    const ti = Number(act.dataset.t), role = act.dataset.role;
    if (act.dataset.act === "undo") { undoSpan(rec, ti, role); renderAll(); return; }
    const same = S.editing && S.editing.t === ti && S.editing.role === role && S.editing.mode === act.dataset.act;
    S.editing = same ? null : { t: ti, role, mode: act.dataset.act };
    S.focus = ti; renderRecord(); return;
  }
  const dec = t.closest("[data-decide]");
  if (dec) { decide(dec.dataset.decide, false); return; }
  const nav = t.closest("[data-nav]");
  if (nav) go(Number(nav.dataset.nav));
});
$("record").addEventListener("input", (e) => {
  if (e.target.id === "note") { review(S.view[S.pos]).note = e.target.value; saveLocal(); }
});
document.addEventListener("mouseup", () => {
  if (!S.editing) return;
  const sp = selectionOffsets(); if (!sp) return;
  const rec = S.view[S.pos];
  setSpan(rec, S.editing.t, S.editing.role, sp, S.editing.mode);
  window.getSelection().removeAllRanges();
  const t = rec.input_text, w = (c) => /[\p{L}\p{N}]/u.test(c || "");
  const cuts = (w(t[sp[0] - 1]) && w(t[sp[0]])) || (w(t[sp[1] - 1]) && w(t[sp[1]]));
  toast(cuts ? `Warning: "${t.slice(sp[0], sp[1])}" starts or ends inside a word. Reselect if that was not intended.`
             : `T${S.editing.t + 1} ${S.editing.role} set to "${anchorText(rec.input_text, spansOf(rec, S.editing.t, S.editing.role))}"`);
  S.editing = null; renderAll();
});
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  const rec = S.view[S.pos];
  const k = e.key.toLowerCase();
  if (k === "escape" && S.editing) { S.editing = null; renderRecord(); }
  else if (k === "j" || e.key === "ArrowDown") { e.preventDefault(); go(1); }
  else if (k === "k" || e.key === "ArrowUp") { e.preventDefault(); go(-1); }
  else if (k === "a" && rec) decide("accepted", true);
  else if (k === "r" && rec) decide("rejected", true);
  else if (/^[1-9]$/.test(k) && rec && Number(k) <= rec.triplets.length) { S.focus = Number(k) - 1; S.editing = null; renderRecord(); }
  else if ("spo".includes(k) && k && rec) {
    const role = { s: "subject", p: "relation", o: "object" }[k];
    S.editing = { t: S.focus, role, mode: "set" }; renderRecord();
  }
});

// ---------- export ----------
function exportRecords() {
  return S.records.map((rec) => {
    const rv = S.reviews[rec.index];
    const text = rec.input_text;
    const triplets = rec.triplets.map((t, i) => {
      const out = JSON.parse(JSON.stringify(t));
      ROLES.forEach((role) => {
        const g = out[`${role}_grounding`];
        const sp = spansOf(rec, i, role);
        g.span = sp; g.anchor_text = anchorText(text, sp);
        delete g.occurrence;
      });
      const cue = relationCue(text, out.relation_grounding.span, [...out.subject_grounding.span, ...out.object_grounding.span]);
      if (cue) out.relation_cue = cue; else delete out.relation_cue;
      return out;
    });
    const anchors = new Map();
    triplets.forEach((t) => ROLES.forEach((role) => {
      const g = t[`${role}_grounding`];
      if (g.span.length) anchors.set(`${g.anchor_type}|${JSON.stringify(g.span)}`, { anchor_text: g.anchor_text, anchor_type: g.anchor_type, span: g.span });
    }));
    const out = { ...rec, anchors: [...anchors.values()].sort((a, b) => a.span[0][0] - b.span[0][0]), triplets };
    if (rv && rv.decision) {
      out.review = { decision: decisionLabel(rec), note: rv.note || "", original_status: rec.review?.original_status || rec.status };
      out.status = rv.decision === "rejected" ? "rejected" : "accepted";
    } else if (rv && rv.note) {
      out.review = { decision: null, note: rv.note, original_status: rec.status };
    }
    return out;
  });
}
const exportText = () => exportRecords().map((r) => JSON.stringify(r)).join("\n") + "\n";
const exportName = () => S.fileName.replace(/\.(jsonl|json|txt)$/i, "").replace(/_reviewed$/, "") + "_reviewed.txt";

$("copyBtn").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(exportText()); toast(`Copied ${S.records.length} records as JSONL. Paste into ${exportName().replace(/\.txt$/, ".jsonl")}`); }
  catch (e) { toast("Copying was blocked by the browser. Use Save reviewed file instead."); }
});
let downloads = null;
$("saveBtn").addEventListener("click", async () => {
  if (!S.records.length) { toast("Open an annotated file first."); return; }
  let text;
  try { text = exportText(); }
  catch (e) { toast(`Could not build the file: ${e.message}`); console.error(e); return; }
  if (downloads) {   // inside claude.ai: platform download (no .jsonl allowed there)
    try { await downloads.save({ filename: exportName(), data: text }); toast(`Saved ${exportName()}. Rename it to .jsonl to use it in the pipeline.`); }
    catch (e) { if (e?.code !== "declined") toast(`Could not save the file (${e?.code || "error"}). Use Copy reviewed JSONL instead.`); }
    return;
  }
  // opened from disk in a normal browser: plain download as .jsonl
  const name = exportName().replace(/\.txt$/, ".jsonl");
  const url = URL.createObjectURL(new Blob([text], { type: "application/jsonl" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast(`Saved ${name}`);
});
if (window.claude?.use) {
  window.claude.use("downloads").then((d) => { downloads = d; $("saveBtn").hidden = !d; }).catch(() => {});
}

let toastTimer;
function toast(msg) { const t = $("toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 3200); }

if (EMBED.example) { S.filters.status = "all"; $("fStatus").value = "all"; }
setRecords(EMBED.records, EMBED.fileName, EMBED.example);
</script>
</body>
</html>
'''


def read_records(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    for r in records:
        for key in ("anchors", "triplets"):
            if isinstance(r.get(key), str):      # files written with --stringify
                r[key] = json.loads(r[key])
    bad = [i for i, r in enumerate(records, 1)
           if not ("index" in r and isinstance(r.get("input_text"), str) and isinstance(r.get("triplets"), list))]
    if bad:
        raise SystemExit(f"{path}: records {bad[:5]} lack index, input_text or triplets")
    return records


def build(records=None, file_name=""):
    embed = {"fileName": file_name, "example": False, "records": records or []}
    data = json.dumps(embed, ensure_ascii=False).replace("</", "<\\/")  # safe inside <script>
    return TEMPLATE.replace("__EMBED__", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate the Anchor Review HTML page.")
    p.add_argument("annotated", nargs="?", help="annotated .jsonl to embed (optional)")
    p.add_argument("-o", "--output", default="anchor_review.html")
    args = p.parse_args()
    records = read_records(args.annotated) if args.annotated else []
    name = Path(args.annotated).name if args.annotated else ""
    Path(args.output).write_text(build(records, name), encoding="utf-8")
    print(f"{args.output}: {len(records)} records embedded" if records else f"{args.output}: empty review page")