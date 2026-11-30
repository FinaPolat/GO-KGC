"""
Double-check the gold entity links of the datapoints against DBpedia.

Step 1 - check (needs internet; run it on a login node or your laptop):

    python check_entity_links.py check --datapoints datapoints/dev datapoints/train datapoints/test \
        --out links_review.csv          # or just: --datapoints datapoints

  For every entity_links entry with "URI": null it asks DBpedia
    * whether dbr:<entity label> exists (SPARQL), and whether it is a redirect or a
      disambiguation page;
    * which resources the DBpedia Lookup service returns for the label (top --k).
  With --check_all it also checks that every non-null URI really exists in DBpedia
  (e.g. dbr:KACY, an airport code, probably does not).
  Answers are cached in --cache, so an interrupted run continues where it stopped.

  links_review.csv has one row per entity AND type: an entity is split by its type in the
  triples, so "English" as a Language and "English" as an EthnicGroup are decided separately.
  Rows are sorted by how often they occur. --previous links_review_decisions.csv carries earlier
  decisions over (as a hint to confirm for a split entity, or for a disambiguation page that
  occurs in several sentences). A row whose records may mean different
  things (several Albanys, all Cities) can be decided per record on the review page.
  Columns:
    status          exact          dbr:<label> exists (redirects already followed)
                    redirect       dbr:<label> redirects; suggested_uri is the target
                    disambiguation dbr:<label> is a disambiguation page; pick from the candidates
                    lookup_only    no dbr:<label>, but Lookup found candidates
                    not_found      nothing in DBpedia
                    error          a request failed (rerun to retry only the failed ones)
                    ok / missing   (--check_all) a non-null URI that exists / does not exist
    suggested_uri   what the script would use
    candidates      Lookup top-k ("uri (label)"), for your decision
    entity_type     the entity's type in the triples (the review unit is name + URI + type)
    example_text    one input text the entity occurs in; more_examples up to 3 others
    previous_decision  the --previous decision for this name + URI, if any
    record_index    set on per-record decision rows written by the review page
    final_uri       EMPTY: fill it in. A URI = use it; "none" = an entity not in DBpedia (null);
                    "string" = a name / code, not an entity: the object becomes a literal
                    (object_type xsd:string) and leaves entity_links; "accept" = take suggested_uri;
                    "per-record" = see the rows with record_index; empty = leave as it is
  Decisions apply most specific first: per record, then per name + URI + type, then per name +
  URI (older decision files without an entity_type column).

  The check also writes links_review.html: open it in a browser to review (sentence with the
  entity highlighted, clickable candidates, keys 1-9 / n / o / j / k), then click "Save decisions";
  it downloads links_review_decisions.csv. Rebuild the page from a CSV with:
    python check_entity_links.py html --review links_review.csv

Step 2 - apply your decisions (no internet needed):

    python check_entity_links.py apply --datapoints datapoints/dev datapoints/train datapoints/test \
        --review links_review_decisions.csv --out_dir datapoints_checked

  Rewrites every .jsonl with the decided URIs (entity_links, and subject_iri / object_iri if
  the datapoints were built with --entity_iris) and prints what changed. The input is not touched.
  Also writes <out_dir>/report.md (links per split, what changed, how it was decided, relations
  marked string, entities left null, warnings) and <out_dir>/changes.csv (every changed link).

Only the Python standard library is used. Be gentle with the public endpoints: --sleep between calls.
"""

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from review_page import write_review_page      # review_page.py, next to this script

SPARQL = "https://dbpedia.org/sparql"
LOOKUP = "https://lookup.dbpedia.org/api/search"
DBR = "http://dbpedia.org/resource/"
HEADERS = {"User-Agent": "oskgc-entity-link-check/1.0", "Accept": "application/json"}


# ---------------------------------------------------------------- HTTP with cache

class Client:
    def __init__(self, cache_path, sleep, retries=3):
        self.cache_path, self.sleep, self.retries = Path(cache_path), sleep, retries
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.n_new = 0
        self.fails_in_a_row = 0

    def get_json(self, url, params, accept="application/json"):
        key = url + "?" + urllib.parse.urlencode(sorted(params.items()))
        if key in self.cache:
            return self.cache[key]
        headers = dict(HEADERS, Accept=accept)
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers=headers)
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500 and e.code != 429:   # the request itself is wrong: retrying won't help
                    return self.failed(url, params, f"HTTP {e.code}")
                err = e
            except Exception as e:                     # network error, timeout
                err = e
            if attempt == self.retries - 1:            # e.g. the Lookup server answers 500 for one query
                return self.failed(url, params, f"{err} (after {self.retries} tries)")
            time.sleep(5 * (attempt + 1))
        self.fails_in_a_row = 0
        time.sleep(self.sleep)
        self.cache[key] = data
        self.n_new += 1
        if self.n_new % 20 == 0:
            self.save()
        return data

    def failed(self, url, params, why):
        """skip this request (not cached, so a rerun retries it); stop if the service seems down"""
        self.fails_in_a_row += 1
        q = params.get("query", "")
        print(f"\n  skipped: {why} for {url} ({q[:80]!r})", flush=True)
        if self.fails_in_a_row >= 10:
            self.save()
            raise SystemExit("10 failed requests in a row: the service seems down. "
                             "Rerun later; answers so far are cached.")
        return None

    def save(self):
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False))


def label_to_dbr(label):
    return DBR + label.strip().replace(" ", "_")


def iri_forms(uri):
    """DBpedia's SPARQL endpoint uses unencoded IRIs (San_Sebastián_...); the data has %-encoded ones"""
    dec = urllib.parse.unquote(uri)
    return [dec] if dec == uri else [dec, uri]


def resource_info(client, uri):
    """-> (exists, redirect target or None, is_disambiguation)"""
    for form in iri_forms(uri):
        if any(c in form for c in '<>"{}|\\^` '):
            continue
        q = f"""SELECT ?redirect (COUNT(DISTINCT ?d) AS ?disamb) (COUNT(*) AS ?n) WHERE {{
                  <{form}> ?p ?o .
                  OPTIONAL {{ <{form}> <http://dbpedia.org/ontology/wikiPageRedirects> ?redirect }}
                  OPTIONAL {{ <{form}> <http://dbpedia.org/ontology/wikiPageDisambiguates> ?d }}
                }} GROUP BY ?redirect"""
        res = client.get_json(SPARQL, {"query": q, "format": "application/sparql-results+json"},
                              accept="application/sparql-results+json")
        if res is None:
            return None, None, None                    # request failed -> status "error"
        rows = res.get("results", {}).get("bindings", [])
        if rows and int(rows[0]["n"]["value"]) > 0:
            red = rows[0].get("redirect", {}).get("value")
            return True, red, int(rows[0]["disamb"]["value"]) > 0
    return False, None, False


def lookup(client, label, k):
    res = client.get_json(LOOKUP, {"query": label, "format": "json", "maxResults": str(k)})
    if res is None:
        return None                                    # request failed
    out = []
    for d in res.get("docs", [])[:k]:
        uri = (d.get("resource") or [""])[0]
        lab = re.sub(r"</?b>", "", (d.get("label") or [""])[0], flags=re.I)
        if uri:
            out.append((uri, lab))
    return out


# ---------------------------------------------------------------- check

def progress(done, total, start, client, width=30):
    """one-line progress bar on stderr: [#####-----] 40/74  54%  0:35 elapsed, ~0:30 left, 61 requests"""
    frac = done / total if total else 1.0
    bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
    el = time.time() - start
    left = el / done * (total - done) if done else 0
    fmt = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
    msg = f"\r[{bar}] {done}/{total} {frac:4.0%}  {fmt(el)} elapsed"
    if done and done < total:
        msg += f", ~{fmt(left)} left"
    sys.stderr.write(msg + f", {client.n_new} new requests   ")
    sys.stderr.flush()

def datapoint_files(folders):
    """(file, split name, path relative to its folder) for every .jsonl under the folders"""
    for d in map(Path, folders):
        for f in sorted(d.rglob("*.jsonl")):
            rel = f.relative_to(d)
            split = d.name if len(folders) > 1 or len(rel.parts) == 1 else rel.parts[0]
            yield f, split, Path(d.name) / rel if len(folders) > 1 else rel


def read_datapoints(folders):
    for f, split, _ in datapoint_files(folders):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield split, json.loads(line)


def entity_types(r):
    """entity name -> its type(s) in this record's triples ("City", or "Language|Person" if
    the same name has two types in one record); the review unit is (name, URI, type)"""
    types = defaultdict(set)
    for t in r.get("triples", []):
        types[t["subject"]].add(t["subject_type"])
        if not str(t["object_type"]).startswith("xsd:"):
            types[t["object"]].add(t["object_type"])
    return {k: "|".join(sorted(v)) for k, v in types.items()}


def read_previous(path):
    """earlier decisions: (name, uri) -> final, and (name, uri, type) -> final (unit rows only)"""
    by_pair, by_type = {}, {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            final = (r.get("final_uri") or "").strip()
            if not final or final.lower() == "per-record" or (r.get("record_index") or "").strip():
                continue
            if final.lower() == "accept":
                final = (r.get("suggested_uri") or "").strip()
            if final.lower() not in ("none", "string"):
                final = normalize_uri(final)
            key = (r["entity_label"], r.get("current_uri") or None)
            if "entity_type" in r:
                by_type[key + (r["entity_type"],)] = final
            else:
                by_pair[key] = final
    return by_pair, by_type


def cmd_check(args):
    client = Client(args.cache, args.sleep)
    units = {}                                        # (name, uri, type) -> occurrences, splits, records
    for split, r in read_datapoints(args.datapoints):
        ty = entity_types(r)
        for e in r.get("entity_links", []):
            if e["URI"] is None or args.check_all:
                key = (e["entity_label"], e["URI"], ty.get(e["entity_label"], ""))
                u = units.setdefault(key, {"occ": 0, "splits": set(), "records": []})
                u["occ"] += 1
                u["splits"].add(split)
                u["records"].append((r["index"], r["input_text"]))
    pairs = sorted({(l, u) for l, u, _ in units}, key=lambda x: (x[0], str(x[1])))
    n_types = Counter((l, u) for l, u, _ in units)
    print(f"{len(pairs)} distinct entities to check, {len(units)} review rows "
          f"({sum(1 for v in n_types.values() if v > 1)} entities split by type)", flush=True)
    prev_pair, prev_type = read_previous(args.previous) if args.previous else ({}, {})

    info, start = {}, time.time()                     # DBpedia answers, once per (name, uri)
    progress(0, len(pairs), start, client)
    try:
        for i, (label, uri) in enumerate(pairs):
            row = {"status": "", "suggested_uri": "", "candidates": ""}
            if uri is not None:                       # --check_all on an existing link
                exists, red, dis = resource_info(client, uri)
                row["status"] = "error" if exists is None else "ok" if exists and not red and not dis else \
                    "redirect" if red else "disambiguation" if dis else "missing"
                row["suggested_uri"] = red or (uri if exists and not dis else "")   # never a disambiguation page
            else:
                exists, red, dis = resource_info(client, label_to_dbr(label))
                if exists is None:
                    row["status"] = "error"
                elif exists and red:
                    row.update(status="redirect", suggested_uri=red)
                elif exists and dis:
                    row["status"] = "disambiguation"
                elif exists:
                    row.update(status="exact", suggested_uri=urllib.parse.unquote(label_to_dbr(label)))
            if row["status"] not in ("ok", "exact"):
                cands = lookup(client, label, args.k)
                if cands is None:
                    row["candidates"] = "LOOKUP FAILED (rerun to retry)"
                    if not row["status"]:
                        row["status"] = "error"
                else:
                    row["candidates"] = " ; ".join(f"{u} ({l})" for u, l in cands)
                    if not row["status"]:
                        row["status"] = "lookup_only" if cands else "not_found"
            info[(label, uri)] = row
            progress(i + 1, len(pairs), start, client)
    finally:
        sys.stderr.write("\n")
        client.save()

    rows, records, carried = [], {}, 0
    for (label, uri, typ), u in sorted(units.items(), key=lambda x: (-x[1]["occ"], x[0][0], x[0][2])):
        texts = list(dict.fromkeys(t for _, t in u["records"]))     # distinct sentences, in order
        prev_any = prev_pair.get((label, uri))
        final = prev_type.get((label, uri, typ))
        status = info[(label, uri)]["status"]
        if final is None and prev_any is not None and n_types[(label, uri)] == 1 \
                and not (status == "disambiguation" and len(texts) > 1):
            final = prev_any                           # not split, not ambiguous: the earlier decision fits
            # (an ambiguous name in several sentences, e.g. Albany, gets it as a hint: one key to confirm)
        row = dict(info[(label, uri)], entity_label=label, current_uri=uri or "", entity_type=typ,
                   occurrences=u["occ"], splits=" ".join(sorted(u["splits"])),
                   previous_decision=prev_any or "", final_uri=final or "", record_index="",
                   example_index=u["records"][0][0], example_text=texts[0],
                   more_examples=" || ".join(texts[1:4]))
        carried += bool(final)
        rows.append(row)
        if row["status"] not in ("ok", "exact") and len(u["records"]) > 1:
            records[f"{label}\t{uri or ''}\t{typ}"] = u["records"]

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    rec_path = Path(args.out).with_suffix(".records.json")
    rec_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    counts = Counter(r["status"] for r in rows)
    print(f"wrote {args.out}: {len(rows)} rows; " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if args.previous:
        split_prev = sum(1 for r in rows if r["previous_decision"] and not r["final_uri"])
        print(f"  {carried} rows carry an earlier decision from {args.previous}; "
              f"{split_prev} rows (split by type, or ambiguous in several sentences) show it as a hint to confirm")
    html_path = Path(args.out).with_suffix(".html")
    write_review_page(args.out, html_path, rec_path)
    print(f"review page: {html_path}  (open it in a browser, decide, click 'Save decisions',\n"
          f"then: apply --review links_review_decisions.csv)")


REVIEW_FIELDS = ["entity_label", "current_uri", "entity_type", "status", "suggested_uri", "candidates",
                 "occurrences", "splits", "previous_decision", "final_uri", "record_index",
                 "example_index", "example_text", "more_examples"]


# ---------------------------------------------------------------- apply

STRING = "string"          # decision: the value is a name / code, i.e. a literal, not an entity


def normalize_uri(u):
    """a URI typed in the review, as a DBpedia resource IRI: the browser page
    https://dbpedia.org/page/X, https://dbpedia.org/resource/X and dbr:X all become
    http://dbpedia.org/resource/X; anything else is kept as typed"""
    u = re.sub(r"^(?:uri\s*:\s*)", "", u.strip(), flags=re.I).strip().strip("<>").strip()   # pasted "URI: ..." or <...>
    m = re.match(r"^(?:https?://(?:www\.)?dbpedia\.org/(?:page|resource)/|dbr:)(.+)$", u)
    return DBR + m.group(1) if m else u


MISSING = object()


def cmd_apply(args):
    # decisions, most specific first: one record > one (name, uri, type) > one (name, uri)
    by_record, by_type, by_pair = {}, {}, {}
    n_fixed, odd = 0, []
    with open(args.review, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            final = (r.get("final_uri") or "").strip()
            low = final.lower()
            if not final or low == "per-record":
                continue
            if low == "accept":
                final = (r.get("suggested_uri") or "").strip()
            new = STRING if low == STRING else None if low == "none" or not final else final
            if new not in (None, STRING):
                fixed = normalize_uri(new)
                n_fixed += fixed != new
                if not fixed.startswith(DBR):
                    odd.append(f"{r['entity_label']}: {new}")
                new = fixed
            pair = (r["entity_label"], r.get("current_uri") or None)
            if (r.get("record_index") or "").strip():
                by_record[pair + (r["record_index"].strip(),)] = new
            elif "entity_type" in r:
                by_type[pair + (r["entity_type"],)] = new
            else:
                by_pair[pair] = new
    decide = list(by_record.values()) + list(by_type.values()) + list(by_pair.values())
    print(f"{len(decide)} decisions read from {args.review} ({len(by_record)} per record, {len(by_type)} per type, "
          f"{len(by_pair)} per entity; {sum(v == STRING for v in decide)} marked string)", flush=True)
    if n_fixed:
        print(f"  {n_fixed} typed URIs normalized to http://dbpedia.org/resource/... (e.g. from dbpedia.org/page/...)")
    for o in odd:
        print(f"  WARNING not a DBpedia resource IRI, used as typed: {o}")

    out_dir = Path(args.out_dir)
    changed, to_literal = 0, 0
    rel_votes = defaultdict(Counter)        # relation -> how its entity objects were decided
    per_split = defaultdict(Counter)        # split -> entries, links, with_uri, null, literal, changed
    change_kinds, decided_by = Counter(), Counter()
    still_null = Counter()                  # entity names left with URI null (NONE)
    warnings = [f"not a DBpedia resource IRI, used as typed: {o}" for o in odd]
    changes = []                            # one row per changed link, for changes.csv
    for f, split, rel in datapoint_files(args.datapoints):
        out = out_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(f, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                r = json.loads(line)
                ty = entity_types(r)
                renamed, strings, keep = {}, set(), []
                per_split[split]["entries"] += 1
                for e in r.get("entity_links", []):
                    pair = (e["entity_label"], e["URI"])
                    typ = ty.get(e["entity_label"], "")
                    d, src = by_record.get(pair + (r["index"],), MISSING), "record"
                    if d is MISSING:
                        d, src = by_type.get(pair + (typ,), MISSING), "type"
                    if d is MISSING:
                        d, src = by_pair.get(pair, MISSING), "entity"
                    if d is MISSING:
                        d, src = e["URI"], "no decision"
                    decided_by[src] += 1
                    per_split[split]["links before"] += 1
                    if d == STRING:
                        strings.add(e["entity_label"])
                        change_kinds["entity -> literal (string)"] += 1
                        changes.append([split, r["index"], e["entity_label"], typ, e["URI"] or "", "string", src])
                        continue
                    if d != e["URI"]:
                        kind = "null -> DBpedia URI (recovered)" if e["URI"] is None else \
                            "DBpedia URI -> null (none)" if d is None else "DBpedia URI -> another URI (corrected)"
                        change_kinds[kind] += 1
                        changes.append([split, r["index"], e["entity_label"], typ, e["URI"] or "", d or "none", src])
                        renamed[e["entity_label"]] = d
                        e["URI"] = d
                        changed += 1
                        per_split[split]["changed"] += 1
                    else:
                        change_kinds["unchanged"] += 1
                    keep.append(e)
                subjects = {t["subject"] for t in r.get("triples", [])}
                for t in r.get("triples", []):
                    if t["object"] in strings and t["object_type"].startswith("xsd:"):
                        continue
                    if t["object"] in strings:        # entity object -> literal
                        t["object_type"] = "xsd:string"
                        if "object_iri" in t:
                            t["object_iri"] = None
                        to_literal += 1
                        per_split[split]["literal"] += 1
                        rel_votes[t["relation"]]["string"] += 1
                    elif not t["object_type"].startswith("xsd:"):
                        rel_votes[t["relation"]]["entity"] += 1
                    for role in ("subject", "object"):  # *_iri only present if built with --entity_iris
                        if f"{role}_iri" in t and t[role] in renamed:
                            t[f"{role}_iri"] = renamed[t[role]]
                for lab in strings & subjects:          # a subject cannot be a literal
                    msg = f"{r['index']}: '{lab}' is a subject; kept as an entity with URI null"
                    print(f"  WARNING {msg}")
                    warnings.append(msg)
                    keep.append({"entity_label": lab, "URI": None})
                r["entity_links"] = keep
                for e in keep:
                    per_split[split]["links after"] += 1
                    if e["URI"] is None:
                        per_split[split]["null"] += 1
                        still_null[e["entity_label"]] += 1
                    else:
                        per_split[split]["with uri"] += 1
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{changed} links changed, {to_literal} objects turned into literals (xsd:string); written to {out_dir}")

    mixed = {rel: c for rel, c in rel_votes.items() if c["string"]}
    if mixed:
        print("\nrelations whose objects you marked as string (string / still entity):")
        for rel, c in sorted(mixed.items(), key=lambda x: -x[1]["string"]):
            note = "all strings: make it a DatatypeProperty with range xsd:string in the ontology" \
                if not c["entity"] else "MIXED: decide whether this relation takes entities or strings"
            print(f"  {rel:35s} {c['string']:4d} / {c['entity']:<4d} {note}")

    # ---- report.md and changes.csv
    with open(out_dir / "changes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "index", "entity_label", "entity_type", "old_uri", "new", "decided_by"])
        w.writerows(changes)
    tot = Counter()
    for c in per_split.values():
        tot.update(c)
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    md = ["# Entity link report", "",
          f"Decisions: `{args.review}` ({len(by_record)} per record, {len(by_type)} per entity and type, "
          f"{len(by_pair)} per entity; {sum(v == STRING for v in decide)} marked string"
          + (f"; {n_fixed} typed URIs normalized" if n_fixed else "") + ").", "",
          "| split | entries | links before | links after | with DBpedia URI | null (NONE) | made literal | changed |",
          "|---|---|---|---|---|---|---|---|"]
    for sp in sorted(per_split, key=lambda x: ["dev", "train", "test"].index(x) if x in ("dev", "train", "test") else 9):
        c = per_split[sp]
        md.append(f"| {sp} | {c['entries']} | {c['links before']} | {c['links after']} | {c['with uri']} "
                  f"({pct(c['with uri'], c['links after'])}) | {c['null']} | {c['literal']} | {c['changed']} |")
    md.append(f"| **total** | {tot['entries']} | {tot['links before']} | {tot['links after']} | {tot['with uri']} "
              f"({pct(tot['with uri'], tot['links after'])}) | {tot['null']} | {tot['literal']} | {tot['changed']} |")
    md += ["", "## What changed", "", "| change | links |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in sorted(change_kinds.items(), key=lambda x: -x[1])]
    md += ["", "Every changed link is listed in `changes.csv` (split, record, entity, type, old URI, new value, "
               "how it was decided).", "",
           "## How each link was decided", "", "| decided by | links |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in sorted(decided_by.items(), key=lambda x: -x[1])]
    md += ["", f"## Relations whose objects were marked string ({len(mixed)})", ""]
    if mixed:
        md += ["| relation | marked string | still entity | |", "|---|---|---|---|"]
        md += [f"| {rel} | {c['string']} | {c['entity']} | "
               f"{'all strings: add to literal_relations.txt' if not c['entity'] else 'mixed: decide'} |"
               for rel, c in sorted(mixed.items(), key=lambda x: -x[1]["string"])]
    else:
        md.append("None: the ontology and the annotation agree.")
    md += ["", f"## Entities left with URI null ({sum(still_null.values())} links, {len(still_null)} distinct)", ""]
    md += [f"- {k} ({v})" for k, v in sorted(still_null.items(), key=lambda x: (-x[1], x[0]))] or ["None."]
    md += ["", f"## Warnings ({len(warnings)})", ""] + ([f"- {x}" for x in warnings] or ["None."])
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"report: {out_dir / 'report.md'}, every change: {out_dir / 'changes.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--datapoints", required=True, nargs="+",
                   help="one or more datapoint folders (e.g. datapoints/dev datapoints/train datapoints/test, "
                        "or just datapoints); all go into ONE review file")
    c.add_argument("--out", default="links_review.csv")
    c.add_argument("--check_all", action="store_true", help="also check that every non-null URI exists")
    c.add_argument("--k", type=int, default=5, help="Lookup candidates per entity")
    c.add_argument("--sleep", type=float, default=0.5, help="seconds between requests")
    c.add_argument("--cache", default="dbpedia_cache.json")
    c.add_argument("--previous", default=None,
                   help="an earlier links_review_decisions.csv: its decisions are carried over (as a hint only "
                        "where an entity is now split into several types)")
    h = sub.add_parser("html", help="rebuild the review page from a review CSV")
    h.add_argument("--review", required=True)
    h.add_argument("--out", default=None, help="default: the CSV name with .html")
    a = sub.add_parser("apply")
    a.add_argument("--datapoints", required=True, nargs="+", help="the same folder(s) as for check")
    a.add_argument("--review", required=True, help="links_review.csv with final_uri filled in")
    a.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "html":
        out = args.out or str(Path(args.review).with_suffix(".html"))
        rec = Path(args.review).with_suffix(".records.json")
        print(f"{write_review_page(args.review, out, rec if rec.exists() else None)} rows -> {out}")
    else:
        cmd_apply(args)


if __name__ == "__main__":
    main()