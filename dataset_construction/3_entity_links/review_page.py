"""
Turn links_review.csv into a single HTML page for reviewing the entity links in a browser.
Used by check_entity_links.py (check writes the page next to the CSV; `html` rebuilds it).

One card per entity AND type (e.g. "English" as a Language and as an EthnicGroup are two cards),
sorted by how often they occur, with up to four example sentences (entity highlighted), the
status, and the choices: suggested URI, earlier decision, Lookup candidates, "none", "string",
"other URI". Candidate links open the DBpedia page. A card whose records mean different things
can be decided per record ("r"). Filters: needs a decision / all / decided, and test only.

Keys: 1-9 pick a choice, n none, s string, o other, r per record, j/k or arrows next/previous.
Decisions are kept in the browser while you work; "Save decisions" downloads
links_review_decisions.csv, which `check_entity_links.py apply --review` reads.
"""

import csv
import html
import json
import re
from pathlib import Path


def parse_candidates(s):
    out = []
    for part in (s or "").split(" ; "):
        part = part.strip()
        if not part or part.startswith("LOOKUP FAILED"):
            continue
        m = re.match(r"^(\S+) \((.*)\)$", part)
        out.append({"uri": m.group(1), "label": m.group(2)} if m else {"uri": part, "label": ""})
    return out


def write_review_page(csv_path, html_path, records_path=None):
    with open(csv_path, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if not (r.get("record_index") or "").strip()]
    records = {}
    if records_path and Path(records_path).exists():
        records = json.loads(Path(records_path).read_text(encoding="utf-8"))
    items = []
    for r in rows:
        key = f"{r['entity_label']}\t{r.get('current_uri', '')}\t{r.get('entity_type', '')}"
        items.append({
            "entity_label": r["entity_label"], "current_uri": r.get("current_uri", ""),
            "entity_type": r.get("entity_type", ""), "status": r["status"],
            "suggested_uri": r.get("suggested_uri", ""), "candidates": parse_candidates(r.get("candidates", "")),
            "lookup_failed": "LOOKUP FAILED" in (r.get("candidates") or ""),
            "previous": r.get("previous_decision", ""), "final_uri": r.get("final_uri", ""),
            "occurrences": int(r.get("occurrences") or 0), "splits": r.get("splits", ""),
            "example_index": r.get("example_index", ""),
            "examples": [r.get("example_text", "")] + [t for t in (r.get("more_examples") or "").split(" || ") if t],
            "records": records.get(key, []),
            "more_examples": r.get("more_examples", ""), "example_text": r.get("example_text", ""),
        })
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    page = TEMPLATE.replace("__DATA__", data).replace("__TITLE__", html.escape(str(csv_path)))
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return len(items)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Entity link review</title>
<style>
:root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --accent:#2f5fd0;
        --hl:#fff1a8; --ok:#1f7a4d; --warn:#a15c00; --bad:#b3261e; --sel:#eef3ff; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --card:#21211f; --ink:#ecebe6; --muted:#a3a29b;
        --line:#3a3936; --accent:#8fb0ff; --hl:#5a4d00; --ok:#6fd3a0; --warn:#f0b45c; --bad:#ff8a80; --sel:#26304a; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, -apple-system, Segoe UI, sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line);
         padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
header h1 { font-size:16px; margin:0 12px 0 0; }
.progress { color:var(--muted); font-variant-numeric:tabular-nums; }
.bar { flex:1 1 160px; height:6px; background:var(--line); border-radius:3px; overflow:hidden; min-width:120px; }
.bar > div { height:100%; background:var(--accent); width:0; }
select, button, input[type=text] { font:inherit; color:inherit; background:var(--card); border:1px solid var(--line);
         border-radius:6px; padding:5px 9px; }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
button { cursor:pointer; }
label.chk { display:flex; gap:6px; align-items:center; color:var(--muted); }
main { max-width:900px; margin:0 auto; padding:16px; }
.help { color:var(--muted); font-size:13px; margin:0 0 12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin:0 0 12px; }
.card.current { outline:2px solid var(--accent); }
.card.done { opacity:.75; }
.top { display:flex; gap:8px; align-items:baseline; flex-wrap:wrap; }
.name { font-weight:650; font-size:17px; }
.badge { font-size:12px; padding:1px 7px; border-radius:10px; border:1px solid currentColor; }
.type { font-size:12px; padding:1px 7px; border-radius:10px; background:var(--sel); color:var(--ink); }
.s-ok, .s-exact { color:var(--ok); } .s-redirect, .s-disambiguation, .s-lookup_only { color:var(--warn); }
.s-not_found, .s-missing, .s-error { color:var(--bad); }
.texts { margin:8px 0 10px; padding-left:18px; }
.texts li { margin:2px 0; }
mark { background:var(--hl); color:inherit; padding:0 2px; border-radius:3px; }
.meta { color:var(--muted); font-size:12px; }
.opt { display:flex; gap:8px; align-items:flex-start; padding:5px 6px; border-radius:6px; cursor:pointer; }
.opt:hover { background:var(--sel); }
.opt.chosen { background:var(--sel); }
.key { font:12px ui-monospace, monospace; color:var(--muted); min-width:16px; text-align:right; padding-top:2px; }
.opt a { color:var(--accent); word-break:break-all; }
.lab { color:var(--muted); }
.tag { font-size:11px; color:var(--warn); margin-left:4px; }
.other input[type=text] { flex:1; min-width:0; }
.opt input[type=radio] { margin-top:4px; }
.recs { width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }
.recs td { border-top:1px solid var(--line); padding:5px 4px; vertical-align:top; }
.recs td.ix { color:var(--muted); white-space:nowrap; }
.recs select { max-width:260px; font-size:13px; padding:3px 6px; }
.empty { color:var(--muted); text-align:center; padding:40px; }
</style></head>
<body>
<header>
  <h1>Entity link review</h1>
  <span class="progress" id="prog"></span>
  <div class="bar"><div id="barfill"></div></div>
  <select id="filter">
    <option value="todo">Needs a decision</option>
    <option value="all">All</option>
    <option value="done">Decided</option>
  </select>
  <label class="chk"><input type="checkbox" id="testonly"> test only</label>
  <button class="primary" id="save">Save decisions</button>
</header>
<main>
  <p class="help">Pick the right DBpedia resource for each entity, or <b>none</b> if it has no DBpedia page.
  Choose <b>string</b> when the value is a name, code or title rather than a thing: it becomes a literal.
  Each card is one entity <i>with one type</i> (the coloured chip), sorted by how often it occurs.
  If its sentences mean different things (several Albanys), choose <b>per record</b> and decide each sentence.
  Keys: <b>1–9</b> choose, <b>n</b> none, <b>s</b> string, <b>o</b> other URI, <b>r</b> per record,
  <b>j/k</b> or arrows next/previous. Choices stay in this browser until you click <b>Save decisions</b>.
  “pre-filled” = found exactly in DBpedia; “decided earlier” = carried over from your last decisions file.
  <br><span class="meta">Source: __TITLE__</span></p>
  <div id="list"></div>
</main>
<script>
const ITEMS = __DATA__;
const KEY = "entity-link-review-v2:" + ITEMS.length + ":" + (ITEMS[0] ? ITEMS[0].entity_label : "");
const PREFILL = new Set(["ok", "exact"]);
let state = {choice: {}, recs: {}};   // choice: i -> {uri, how}; recs: i -> {record index -> value}
try { state = JSON.parse(localStorage.getItem(KEY) || "null") || state; } catch (e) {}
const choice = state.choice, recs = state.recs;
const asChoice = f => { const fl = f.toLowerCase(); return fl === "none" ? {uri: "", how: "none"}
  : fl === "string" ? {uri: "", how: "string"} : {uri: f, how: "loaded"}; };
ITEMS.forEach((it, i) => {
  if (choice[i]) return;
  const f = (it.final_uri || "").trim();
  if (f && f.toLowerCase() !== "per-record") choice[i] = asChoice(f);
  else if (PREFILL.has(it.status) && it.suggested_uri) choice[i] = {uri: it.suggested_uri, how: "prefill"};
});
let current = -1;

function persist() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function highlight(text, label) {
  const t = esc(text), l = esc(label);
  const i = t.toLowerCase().indexOf(l.toLowerCase());
  return i < 0 ? t : t.slice(0, i) + "<mark>" + t.slice(i, i + l.length) + "</mark>" + t.slice(i + l.length);
}
const short = u => { try { return decodeURIComponent(u.replace("http://dbpedia.org/resource/", "dbr:")); } catch (e) { return u; } };
function options(it) {
  const seen = new Set(), out = [];
  const add = (uri, label, tag) => { if (uri && /^https?:/.test(uri) && !seen.has(uri)) { seen.add(uri); out.push({uri, label, tag}); } };
  add(it.previous, "", "earlier decision");
  add(it.suggested_uri, "", it.status === "redirect" ? "redirect target" : "suggested");
  if (it.current_uri) add(it.current_uri, "", "current");
  it.candidates.forEach(c => add(c.uri, c.label, ""));
  return out;
}
function decided(i) { return !!choice[i] && (choice[i].how !== "per-record"
  || Object.values(recs[i] || {}).filter(Boolean).length >= ITEMS[i].records.length); }
function visible() {
  const f = document.getElementById("filter").value, t = document.getElementById("testonly").checked;
  return ITEMS.map((_, i) => i).filter(i => (!t || ITEMS[i].splits.split(" ").includes("test"))
    && (f === "all" || (f === "todo" ? !decided(i) : decided(i))));
}
function recSelect(i, ix, opts) {
  const v = (recs[i] || {})[ix] || "";
  let s = `<select data-i="${i}" data-ix="${esc(ix)}"><option value="">(keep current)</option>`;
  opts.forEach(o => { s += `<option value="${esc(o.uri)}"${v === o.uri ? " selected" : ""}>${esc(short(o.uri))}</option>`; });
  s += `<option value="none"${v === "none" ? " selected" : ""}>none (not in DBpedia)</option>`;
  s += `<option value="string"${v === "string" ? " selected" : ""}>string (a value)</option></select>`;
  return s;
}
function render() {
  const vis = visible(), list = document.getElementById("list");
  if (!vis.includes(current)) current = vis.length ? vis[0] : -1;
  list.innerHTML = vis.length ? "" : '<div class="empty">Nothing here. Switch the filter, or save your decisions.</div>';
  vis.forEach(i => {
    const it = ITEMS[i], ch = choice[i], opts = options(it), per = ch && ch.how === "per-record";
    const card = document.createElement("div");
    card.className = "card" + (i === current ? " current" : "") + (decided(i) ? " done" : "");
    card.id = "c" + i;
    const nRec = it.records.length, nDone = Object.values(recs[i] || {}).filter(Boolean).length;
    let h = `<div class="top"><span class="name">${esc(it.entity_label)}</span>
      ${it.entity_type ? `<span class="type">${esc(it.entity_type)}</span>` : ""}
      <span class="badge s-${esc(it.status)}">${esc(it.status.replace("_", " "))}</span>
      ${ch && ch.how === "prefill" ? '<span class="tag">pre-filled</span>' : ""}
      ${ch && ch.how === "loaded" ? '<span class="tag">decided earlier</span>' : ""}
      <span class="meta">${it.occurrences}× in ${esc(it.splits)}</span></div><ul class="texts">`;
    it.examples.forEach(t => { h += `<li>${highlight(t, it.entity_label)}</li>`; });
    h += `</ul>`;
    if (!per) {
      opts.forEach((o, k) => {
        const on = ch && ch.uri === o.uri && !["none", "string", "per-record"].includes(ch.how);
        h += `<label class="opt${on ? " chosen" : ""}"><span class="key">${k < 9 ? k + 1 : ""}</span>
          <input type="radio" name="r${i}" ${on ? "checked" : ""} data-i="${i}" data-uri="${esc(o.uri)}">
          <span><a href="${esc(o.uri)}" target="_blank" rel="noopener">${esc(short(o.uri))}</a>
          ${o.label ? `<span class="lab"> — ${esc(o.label)}</span>` : ""}${o.tag ? `<span class="tag">${esc(o.tag)}</span>` : ""}</span></label>`;
      });
      if (!opts.length) h += `<div class="meta">${it.lookup_failed ? "Lookup failed for this entity; rerun the check or enter a URI." : "No candidates found."}</div>`;
      if (it.previous && !/^https?:/.test(it.previous)) h += `<div class="meta">Earlier decision: ${esc(it.previous)}</div>`;
      const noneOn = ch && ch.how === "none", strOn = ch && ch.how === "string", otherOn = ch && ch.how === "other";
      h += `<label class="opt${noneOn ? " chosen" : ""}"><span class="key">n</span>
          <input type="radio" name="r${i}" ${noneOn ? "checked" : ""} data-i="${i}" data-none="1"><span><b>none</b> — an entity, but not in DBpedia</span></label>
        <label class="opt${strOn ? " chosen" : ""}"><span class="key">s</span>
          <input type="radio" name="r${i}" ${strOn ? "checked" : ""} data-i="${i}" data-string="1"><span><b>string</b> — a name or value, not an entity (becomes a literal)</span></label>
        <label class="opt other${otherOn ? " chosen" : ""}"><span class="key">o</span>
          <input type="radio" name="r${i}" ${otherOn ? "checked" : ""} data-i="${i}" data-other="1">
          <input type="text" placeholder="other URI, e.g. http://dbpedia.org/resource/..." data-i="${i}" value="${otherOn ? esc(ch.uri) : ""}"></label>`;
      if (nRec > 1) h += `<label class="opt"><span class="key">r</span><input type="radio" name="r${i}" data-i="${i}" data-per="1"><span><b>per record</b> — the ${nRec} sentences do not all mean the same thing</span></label>`;
    } else {
      h += `<div class="meta">Per record: ${nDone} of ${nRec} decided; undecided records keep their current link.
        <a href="#" data-back="${i}">back to one decision for all</a></div><table class="recs">`;
      it.records.forEach(([ix, t]) => { h += `<tr><td class="ix">${esc(ix)}</td><td>${highlight(t, it.entity_label)}</td><td>${recSelect(i, ix, opts)}</td></tr>`; });
      h += `</table>`;
    }
    card.innerHTML = h;
    card.addEventListener("click", () => { if (current !== i) { current = i; markCurrent(); } });
    list.appendChild(card);
  });
  list.querySelectorAll('input[type=radio]').forEach(el => el.addEventListener("change", () => {
    const i = +el.dataset.i;
    if (el.dataset.none) set(i, {uri: "", how: "none"});
    else if (el.dataset.string) set(i, {uri: "", how: "string"});
    else if (el.dataset.per) set(i, {uri: "", how: "per-record"}, false);
    else if (el.dataset.other) { const t = el.parentNode.querySelector("input[type=text]"); t.focus(); if (t.value.trim()) set(i, {uri: t.value.trim(), how: "other"}); }
    else set(i, {uri: el.dataset.uri, how: "pick"});
  }));
  list.querySelectorAll('input[type=text]').forEach(el => el.addEventListener("change", () => {
    const i = +el.dataset.i; if (el.value.trim()) set(i, {uri: el.value.trim(), how: "other"}, false);
  }));
  list.querySelectorAll('.recs select').forEach(el => el.addEventListener("change", () => {
    const i = +el.dataset.i; recs[i] = recs[i] || {}; recs[i][el.dataset.ix] = el.value; persist(); updateProgress();
    if (decided(i)) { const vis = visible(); current = vis.find(k => k > i) ?? i; render(); markCurrent(); return; }
    const m = document.querySelector(`#c${i} .meta`);
    if (m) m.firstChild.textContent = `Per record: ${Object.values(recs[i]).filter(Boolean).length} of ${ITEMS[i].records.length} decided; undecided records keep their current link. `;
  }));
  list.querySelectorAll('a[data-back]').forEach(el => el.addEventListener("click", e => {
    e.preventDefault(); const i = +el.dataset.back; delete choice[i]; persist(); render(); markCurrent();
  }));
  updateProgress();
}
function markCurrent() {
  document.querySelectorAll(".card.current").forEach(c => c.classList.remove("current"));
  const c = document.getElementById("c" + current);
  if (c) { c.classList.add("current"); c.scrollIntoView({block: "nearest", behavior: "smooth"}); }
}
function set(i, val, advance = true) {
  choice[i] = val; persist();
  const vis = visible(), pos = vis.indexOf(i);
  const filter = document.getElementById("filter").value;
  if (advance) current = filter === "todo" ? (vis[pos + 1] ?? vis[pos - 1] ?? -1) : (vis[pos + 1] ?? i);
  else current = i;
  render(); markCurrent();
}
function updateProgress() {
  const t = document.getElementById("testonly").checked;
  const idx = ITEMS.map((_, i) => i).filter(i => !t || ITEMS[i].splits.split(" ").includes("test"));
  const d = idx.filter(decided).length;
  const links = idx.reduce((a, i) => a + ITEMS[i].occurrences, 0), dl = idx.filter(decided).reduce((a, i) => a + ITEMS[i].occurrences, 0);
  document.getElementById("prog").textContent = `${d} / ${idx.length} decided · ${links ? Math.round(100 * dl / links) : 100}% of links`;
  document.getElementById("barfill").style.width = (links ? 100 * dl / links : 100) + "%";
}
document.getElementById("filter").addEventListener("change", () => { render(); markCurrent(); });
document.getElementById("testonly").addEventListener("change", () => { render(); markCurrent(); });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" && e.target.type === "text") { if (e.key === "Escape") e.target.blur(); return; }
  if (e.target.tagName === "SELECT" || current < 0) return;
  const vis = visible(), pos = vis.indexOf(current), it = ITEMS[current];
  if (e.key === "j" || e.key === "ArrowDown") { current = vis[Math.min(pos + 1, vis.length - 1)]; markCurrent(); e.preventDefault(); }
  else if (e.key === "k" || e.key === "ArrowUp") { current = vis[Math.max(pos - 1, 0)]; markCurrent(); e.preventDefault(); }
  else if (choice[current] && choice[current].how === "per-record") return;
  else if (e.key === "n") set(current, {uri: "", how: "none"});
  else if (e.key === "s") set(current, {uri: "", how: "string"});
  else if (e.key === "r" && it.records.length > 1) set(current, {uri: "", how: "per-record"}, false);
  else if (e.key === "o") { const t = document.querySelector(`#c${current} input[type=text]`); if (t) { t.focus(); e.preventDefault(); } }
  else if (/^[1-9]$/.test(e.key)) { const o = options(it)[+e.key - 1]; if (o) set(current, {uri: o.uri, how: "pick"}); }
});
document.getElementById("save").addEventListener("click", () => {
  const cols = ["entity_label", "current_uri", "entity_type", "status", "suggested_uri", "candidates", "occurrences", "splits",
                "previous_decision", "final_uri", "record_index", "example_index", "example_text", "more_examples"];
  const q = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const lines = [cols.join(",")];
  ITEMS.forEach((it, i) => {
    const ch = choice[i];
    const final = !ch ? "" : ch.how === "none" ? "none" : ch.how === "string" ? "string" : ch.how === "per-record" ? "per-record" : ch.uri;
    const cands = it.candidates.map(c => `${c.uri} (${c.label})`).join(" ; ");
    const base = [it.entity_label, it.current_uri, it.entity_type, it.status, it.suggested_uri, cands, it.occurrences, it.splits, it.previous];
    lines.push(base.concat([final, "", it.example_index, it.example_text, it.more_examples]).map(q).join(","));
    if (ch && ch.how === "per-record")
      it.records.forEach(([ix, t]) => { const v = (recs[i] || {})[ix]; if (v) lines.push(base.concat([v, ix, ix, t, ""]).map(q).join(",")); });
  });
  const blob = new Blob([lines.join("\n") + "\n"], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "links_review_decisions.csv"; a.click();
  const left = ITEMS.filter((_, i) => !decided(i)).length;
  if (left) alert(`Saved. ${left} rows have no decision yet; they keep their current link (null stays null).`);
});
render(); markCurrent();
</script>
</body></html>
"""