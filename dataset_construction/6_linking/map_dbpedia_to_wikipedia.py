"""
1) Map every DBpedia URI in `entity_links` to its English Wikipedia page ID and Wikidata QID,
   and flag mappings that may be wrong:
     - the title now redirects to a SECTION of another article (merged entity)
     - the title now is a DISAMBIGUATION page
     - the title is not found on Wikipedia any more
     - Wikipedia's answer disagrees with DBpedia's own dbo:wikiPageID / owl:sameAs Wikidata link
2) Build an entity-mention file where every entity anchor (including pronouns like "it")
   is resolved to its canonical entity name via the triplets, plus its gold page ID / QID.

Outputs (in --output_folder):
    dbpedia_uri_to_wikipedia.json   URI -> {pageid, QID, checks, status}
    needs_review.tsv                rows to check by hand
    entity_mentions.jsonl           one row per entity anchor

Usage:
    python map_dbpedia_to_wikipedia.py --input_file dev_full.jsonl --output_folder wiki_maps
"""
import os
import csv
import json
import time
import argparse
from urllib.parse import unquote
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

WP_API = "https://en.wikipedia.org/w/api.php"
WD_API = "https://www.wikidata.org/w/api.php"
DBPEDIA_SPARQL = "https://dbpedia.org/sparql"
HEADERS = {"User-Agent": "DBpediaToWikipediaMapper/1.1 (contact: your_email@example.com)"}
DBPEDIA_PREFIX = "http://dbpedia.org/resource/"
WIKIDATA_PREFIX = "http://www.wikidata.org/entity/"


def read_jsonL(file):
    with open(file, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonL(data, file):
    with open(file, "w", encoding="utf-8") as f:
        for line in data:
            json.dump(line, f, ensure_ascii=False)
            f.write("\n")


def uri_to_title(uri):
    """http://dbpedia.org/resource/Juan_Per%C3%B3n -> 'Juan Perón'"""
    return unquote(uri[len(DBPEDIA_PREFIX):]).replace("_", " ")


def http_get(url, params, max_tries=3, method="get"):
    for attempt in range(max_tries):
        try:
            if method == "post":
                r = requests.post(url, data=params, headers=HEADERS, timeout=60)
            else:
                r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"Request to {url} failed (attempt {attempt + 1}): {e}")
            time.sleep(5 * (attempt + 1))
    return None


# --------------------------------------------------------------------------- Wikipedia

def query_wikipedia_batch(titles):
    """Query up to 50 titles at once. Returns {original_title: {...} or None}."""
    params = {
        "action": "query",
        "titles": "|".join(titles),
        "redirects": 1,                               # follow redirects to the current page
        "prop": "pageprops",
        "ppprop": "wikibase_item|disambiguation",     # Wikidata QID + disambiguation marker
        "format": "json",
        "formatversion": 2,
    }
    data = http_get(WP_API, params)
    if data is None:
        return {t: {"error": "request_failed"} for t in titles}
    q = data.get("query", {})

    # Follow the chain: original -> normalized -> redirected target
    norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
    redir = {rd["from"]: rd for rd in q.get("redirects", [])}
    pages = {p["title"]: p for p in q.get("pages", [])}

    out = {}
    for t in titles:
        normalized = norm.get(t, t)
        rd = redir.get(normalized)
        final = rd["to"] if rd else normalized
        p = pages.get(final)
        if p is None or p.get("missing") or p.get("invalid"):
            out[t] = None
            continue
        props = p.get("pageprops", {})
        out[t] = {
            "wikipedia_title": p["title"],
            "wikipedia_pageid": p["pageid"],
            "wikidata_id": props.get("wikibase_item"),
            "redirected": rd is not None,
            "redirect_fragment": (rd or {}).get("tofragment"),   # e.g. 'History' in 'Bar#History'
            "is_disambiguation": "disambiguation" in props,
        }
    return out


# --------------------------------------------------------------------------- DBpedia

def query_dbpedia_batch(uris):
    """
    Ask DBpedia for its own Wikipedia page ID and Wikidata link of each URI.
    If the DBpedia resource is itself a redirect now, use the redirect target's values.
    Returns {uri: {"dbpedia_pageid": int|None, "dbpedia_wikidata_ids": [..]}}.
    """
    values = " ".join(f"<{u}>" for u in uris)
    query = f"""
    PREFIX dbo: <http://dbpedia.org/ontology/>
    PREFIX owl: <http://www.w3.org/2002/07/owl#>
    SELECT ?s ?pid ?rpid
           (GROUP_CONCAT(DISTINCT STR(?wd);  separator=" ") AS ?wds)
           (GROUP_CONCAT(DISTINCT STR(?rwd); separator=" ") AS ?rwds)
    WHERE {{
      VALUES ?s {{ {values} }}
      OPTIONAL {{ ?s dbo:wikiPageID ?pid }}
      OPTIONAL {{ ?s owl:sameAs ?wd . FILTER(STRSTARTS(STR(?wd), "{WIKIDATA_PREFIX}")) }}
      OPTIONAL {{
        ?s dbo:wikiPageRedirects ?r .
        OPTIONAL {{ ?r dbo:wikiPageID ?rpid }}
        OPTIONAL {{ ?r owl:sameAs ?rwd . FILTER(STRSTARTS(STR(?rwd), "{WIKIDATA_PREFIX}")) }}
      }}
    }} GROUP BY ?s ?pid ?rpid
    """
    data = http_get(DBPEDIA_SPARQL, {"query": query, "format": "application/sparql-results+json"},
                    method="post")
    if data is None:
        return None

    def qids(s):
        return sorted({w[len(WIKIDATA_PREFIX):] for w in s.split() if w})

    out = {}
    for b in data["results"]["bindings"]:
        u = b["s"]["value"]
        rpid = b.get("rpid", {}).get("value")
        pid = b.get("pid", {}).get("value")
        rwds = qids(b.get("rwds", {}).get("value", ""))
        wds = qids(b.get("wds", {}).get("value", ""))
        out[u] = {
            # prefer the redirect target: a redirect resource's own page ID is the redirect page
            "dbpedia_pageid": int(rpid) if rpid else (int(pid) if pid else None),
            "dbpedia_wikidata_ids": rwds or wds,
        }
    return out


# --------------------------------------------------------------------------- Wikidata

def resolve_qid_redirects(qids, batch_size=50):
    """Map possibly merged/redirected QIDs to their current QID."""
    current = {}
    qids = sorted(set(qids))
    for i in range(0, len(qids), batch_size):
        batch = qids[i:i + batch_size]
        data = http_get(WD_API, {"action": "wbgetentities", "ids": "|".join(batch),
                                 "props": "info", "redirects": "yes", "format": "json"})
        if data is None:
            continue
        for key, ent in data.get("entities", {}).items():
            src = ent.get("redirects", {}).get("from", key)
            current[src] = ent.get("id", key) if "missing" not in ent else None
        time.sleep(0.2)
    return current


# --------------------------------------------------------------------------- main mapping

def is_risky(info):
    """Wikipedia answers that are worth an independent DBpedia check."""
    return (info is None or "error" in info or info["redirected"]
            or info["is_disambiguation"] or not info["wikidata_id"])


def fetch_dbpedia(uris, cache_file, batch_size=20, workers=4):
    """Query DBpedia for `uris` in parallel batches, caching answers on disk."""
    cache = {}
    if cache_file and os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            cache = json.load(f)
    todo = [u for u in uris if u not in cache]
    if todo:
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(query_dbpedia_batch, b): b for b in batches}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Querying DBpedia"):
                batch, res = futures[fut], fut.result()
                if res is None:          # request failed: leave uncached so a rerun retries it
                    continue
                for u in batch:          # cache "no info" too, so we don't ask again
                    cache[u] = res.get(u, {"dbpedia_pageid": None, "dbpedia_wikidata_ids": []})
                if cache_file:
                    with open(cache_file, "w", encoding="utf-8") as f:
                        json.dump(cache, f, ensure_ascii=False)
    return {u: cache[u] for u in uris if u in cache}


def build_uri_map(data, batch_size=50, cross_check="risky", cache_file=None):
    """cross_check: 'risky' (default), 'all' or 'none'."""
    uris = sorted({e["URI"] for r in data for e in r["entity_links"] if e.get("URI")})
    title_of = {u: uri_to_title(u) for u in uris}
    titles = sorted(set(title_of.values()))

    wp = {}
    for i in tqdm(range(0, len(titles), batch_size), desc="Querying Wikipedia"):
        wp.update(query_wikipedia_batch(titles[i:i + batch_size]))
        time.sleep(0.2)

    if cross_check == "all":
        to_check = uris
    elif cross_check == "risky":
        to_check = [u for u in uris if is_risky(wp.get(title_of[u]))]
    else:
        to_check = []
    print(f"DBpedia cross-check for {len(to_check)}/{len(uris)} URIs")
    checked = set(to_check)
    db = fetch_dbpedia(to_check, cache_file) if to_check else {}
    failed = checked - set(db)

    # Normalise QIDs on both sides, so a merged Wikidata item is not reported as a mismatch
    all_qids = [v["wikidata_id"] for v in wp.values() if v and v.get("wikidata_id")]
    db_qids = [q for v in db.values() for q in v["dbpedia_wikidata_ids"]]
    # only QIDs that take part in a comparison need redirect resolution
    all_qids = [wp[title_of[u]]["wikidata_id"] for u in db
                if wp.get(title_of[u]) and wp[title_of[u]].get("wikidata_id")] + db_qids
    current_qid = resolve_qid_redirects(all_qids) if all_qids else {}
    cur = lambda q: current_qid.get(q, q)

    uri_map = {}
    for u in uris:
        info = wp.get(title_of[u])
        entry = {
            "dbpedia_title": title_of[u],
            "wikipedia_title": None, "wikipedia_pageid": None, "wikidata_id": None,
            "redirected": False, "redirect_fragment": None, "is_disambiguation": False,
        }
        flags = []
        if info is None:
            flags.append("not_found_on_wikipedia")
        elif "error" in info:
            flags.append("wikipedia_request_failed")
        else:
            entry.update(info)
            if info["redirect_fragment"]:
                flags.append("redirects_to_section")
            if info["is_disambiguation"]:
                flags.append("disambiguation_page")
            if not info["wikidata_id"]:
                flags.append("no_wikidata_id")

        if u in failed:
            flags.append("dbpedia_request_failed")
        elif u in checked:
            d = db.get(u)
            entry["dbpedia_pageid"] = d["dbpedia_pageid"] if d else None
            entry["dbpedia_wikidata_ids"] = d["dbpedia_wikidata_ids"] if d else []
            verified = False
            if d and entry["wikipedia_pageid"] is not None:
                if d["dbpedia_pageid"] is not None:
                    if d["dbpedia_pageid"] == entry["wikipedia_pageid"]:
                        verified = True
                    else:
                        flags.append("pageid_differs_from_dbpedia")
                if d["dbpedia_wikidata_ids"] and entry["wikidata_id"]:
                    if cur(entry["wikidata_id"]) in {cur(q) for q in d["dbpedia_wikidata_ids"]}:
                        verified = True
                    else:
                        flags.append("wikidata_differs_from_dbpedia")
            if not verified and not flags:
                flags.append("unverified_no_dbpedia_info")

        entry["dbpedia_checked"] = u in checked and u not in failed
        entry["flags"] = flags
        # these alone are soft warnings; everything else needs a look
        soft = {"unverified_no_dbpedia_info", "dbpedia_request_failed"}
        hard = [f for f in flags if f not in soft]
        entry["status"] = "needs_review" if hard else ("unverified" if flags else "ok")
        uri_map[u] = entry
    return uri_map


OVERRIDE_COLUMNS = ["dbpedia_uri", "index", "wikipedia_pageid", "wikidata_id", "wikipedia_title", "note"]


def load_overrides(path):
    """
    Hand-made fixes, TSV with columns: dbpedia_uri, index, wikipedia_pageid, wikidata_id,
    wikipedia_title, note.
      - index empty   -> the fix applies to every occurrence of the URI
      - index set     -> the fix applies only to that record (for a URI that the dataset uses
                         for different entities in different sentences, e.g. Labour_Party)
    Leave an ID empty or write NIL when the entity has none (e.g. no own Wikipedia page,
    but a Wikidata item). Both empty/NIL = the entity is NIL.
    The 'index' column is optional, so older overrides files still work.
    Returns (uri_level, record_level) with record_level = {uri: {index: fix}}.
    """
    if not path or not os.path.exists(path):
        return {}, {}
    nil = lambda x: None if (x or "").strip() in ("", "NIL", "None") else x.strip()
    uri_level, record_level = {}, {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            u = (row.get("dbpedia_uri") or "").strip()
            if not u or u.startswith("#"):
                continue
            pid = nil(row.get("wikipedia_pageid"))
            fix = {"wikipedia_pageid": int(pid) if pid else None,
                   "wikidata_id": nil(row.get("wikidata_id")),
                   "wikipedia_title": nil(row.get("wikipedia_title")),
                   "note": (row.get("note") or "").strip()}
            fix["status"] = "manual" if (fix["wikipedia_pageid"] or fix["wikidata_id"]) else "manual_nil"
            idx = (row.get("index") or "").strip()
            if idx:
                record_level.setdefault(u, {})[idx] = fix
            else:
                uri_level[u] = fix
    return uri_level, record_level


def apply_overrides(uri_map, overrides, record_overrides=None):
    record_overrides = record_overrides or {}
    # start from the automatic result, so removing a line from overrides.tsv really undoes it
    for e in uri_map.values():
        if "automatic" in e:
            e.update(e.pop("automatic"))
            e.pop("note", None)
        e.pop("per_record", None)
    unknown = [u for u in list(overrides) + list(record_overrides) if u not in uri_map]
    if unknown:
        print(f"Warning: {len(unknown)} override URIs are not in the data, e.g. {unknown[:3]}")
    for u, o in overrides.items():
        if u in uri_map:
            e = uri_map[u]
            e["automatic"] = {k: e.get(k) for k in ("wikipedia_title", "wikipedia_pageid", "wikidata_id", "status")}
            e.update(o)
    for u, recs in record_overrides.items():
        if u in uri_map:
            uri_map[u]["per_record"] = recs   # record index -> fix; takes precedence over the URI-level value
    return uri_map


def occurrences_by_uri(datasets):
    occ = {}
    for data in datasets.values():
        for r in data:
            for e in r["entity_links"]:
                if e.get("URI"):
                    occ.setdefault(e["URI"], set()).add(r["index"])
    return occ


def write_review_file(uri_map, datasets, path):
    """
    datasets: {name: records}. One row per URI that is not 'ok' and not fixed by hand,
    with occurrence counts per file and an example sentence to help decide.
    """
    freq, example = {}, {}
    for name, data in datasets.items():
        for r in data:
            for e in r["entity_links"]:
                u = e.get("URI")
                if u:
                    freq.setdefault(u, {}).setdefault(name, 0)
                    freq[u][name] += 1
                    example.setdefault(u, r["input_text"])
    total = lambda u: sum(freq.get(u, {}).values())
    occ = occurrences_by_uri(datasets)
    open_records = lambda u: occ.get(u, set()) - set(uri_map[u].get("per_record", {}))
    rows = [(u, v) for u, v in uri_map.items()
            if v["status"] in ("needs_review", "unverified") and open_records(u)]
    rows.sort(key=lambda x: (x[1]["status"] != "needs_review", -total(x[0])))
    names = list(datasets)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["status", "flags", "occurrences"] + [f"occ_{n}" for n in names] +
                   ["dbpedia_uri", "wikipedia_title", "redirect_fragment", "wikipedia_pageid",
                    "dbpedia_pageid", "wikidata_id", "dbpedia_wikidata_ids", "example_sentence",
                    "decided_records"])
        for u, v in rows:
            w.writerow([v["status"], ",".join(v["flags"]), total(u)] +
                       [freq.get(u, {}).get(n, 0) for n in names] +
                       [u, v["wikipedia_title"], v["redirect_fragment"] or "",
                        v["wikipedia_pageid"], v.get("dbpedia_pageid"),
                        v["wikidata_id"], " ".join(v.get("dbpedia_wikidata_ids", [])),
                        example.get(u, ""),
                        f"{len(occ.get(u, set())) - len(open_records(u))}/{len(occ.get(u, set()))}"])
    return len(rows)


# --------------------------------------------------------------------------- mentions

def build_mentions(data, uri_map):
    """
    One row per entity anchor. Coreference is resolved through the triplets:
    the anchor span is matched to a triplet's subject/object grounding, and the triplet's
    canonical subject/object name is looked up in entity_links.
    """
    mentions = []
    for r in data:
        label2uri = {e["entity_label"]: e.get("URI") for e in r["entity_links"]}

        span2canon = {}
        for t in r["triplets"]:
            for side in ("subject", "object"):
                g = t[f"{side}_grounding"]
                if g["anchor_type"] == "entity":
                    span2canon[json.dumps(g["span"])] = t[side]

        for a in r["anchors"]:
            if a["anchor_type"] != "entity":
                continue
            canon = span2canon.get(json.dumps(a["span"]))
            uri = label2uri.get(canon) if canon else None
            info = uri_map.get(uri, {}) if uri else {}
            info = info.get("per_record", {}).get(r["index"], info)   # per-sentence fix wins
            mentions.append({
                "index": r["index"],
                "anchor_text": a["anchor_text"],          # surface form, may be "it", "he", ...
                "span": a["span"],
                "mention": canon or a["anchor_text"],     # coref-resolved name
                "is_coreferent": canon is not None and canon != a["anchor_text"],
                "URI": uri,
                "gold_pageid": info.get("wikipedia_pageid"),
                "gold_wikidata_id": info.get("wikidata_id"),
                "mapping_status": info.get("status"),
            })
    return mentions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_files", nargs="+", default=["dev_full.jsonl"],
                   help="One or more jsonl files (e.g. train and dev). They share one URI map.")
    p.add_argument("--output_folder", default="wiki_maps")
    p.add_argument("--uri_map", default=None,
                   help="Reuse an existing uri map json instead of querying again.")
    p.add_argument("--overrides", default=None,
                   help="TSV with hand-made fixes (default: <output_folder>/overrides.tsv).")
    p.add_argument("--cross_check", choices=["risky", "all", "none"], default="risky",
                   help="Which URIs to verify against DBpedia: only redirected / missing / "
                        "disambiguation / no-QID ones (default), all of them, or none.")
    args = p.parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    datasets = {}
    for path in args.input_files:
        name = os.path.splitext(os.path.basename(path))[0]
        datasets[name] = read_jsonL(path)
        print(f"Loaded {len(datasets[name])} records from {path}")
    all_data = [r for d in datasets.values() for r in d]

    out_map = os.path.join(args.output_folder, "dbpedia_uri_to_wikipedia.json")
    if args.uri_map:
        with open(args.uri_map, encoding="utf-8") as f:
            uri_map = json.load(f)
    else:
        uri_map = build_uri_map(all_data, cross_check=args.cross_check,
                                cache_file=os.path.join(args.output_folder, "dbpedia_cache.json"))

    overrides_path = args.overrides or os.path.join(args.output_folder, "overrides.tsv")
    if not os.path.exists(overrides_path):
        with open(overrides_path, "w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="\t").writerow(OVERRIDE_COLUMNS)
        print(f"Created empty overrides file -> {overrides_path}")
    overrides, record_overrides = load_overrides(overrides_path)
    uri_map = apply_overrides(uri_map, overrides, record_overrides)
    n_rec = sum(len(v) for v in record_overrides.values())
    print(f"Applied {len(overrides)} manual overrides"
          + (f" and {n_rec} per-record overrides for {len(record_overrides)} URIs" if n_rec else "")
          + f" from {overrides_path}")
    occ = occurrences_by_uri(datasets)
    stray = [(u, i) for u, recs in record_overrides.items() for i in recs if i not in occ.get(u, set())]
    if stray:
        print(f"Warning: {len(stray)} per-record overrides do not match a record using that URI, e.g. {stray[:3]}")

    with open(out_map, "w", encoding="utf-8") as f:
        json.dump(uri_map, f, ensure_ascii=False, indent=2)

    counts = {}
    for u, v in uri_map.items():
        status = v["status"]
        if v.get("per_record") and status in ("needs_review", "unverified"):
            status = "decided_per_record" if not (occ.get(u, set()) - set(v["per_record"])) else "partly_decided_per_record"
        counts[status] = counts.get(status, 0) + 1
        if not v["status"].startswith("manual"):
            for fl in v["flags"]:
                counts[fl] = counts.get(fl, 0) + 1
    print(f"Mapped {len(uri_map)} URIs -> {out_map}")
    for k, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {n}")

    review = os.path.join(args.output_folder, "needs_review.tsv")
    n = write_review_file(uri_map, datasets, review)
    print(f"{n} URIs left to look at -> {review} (needs_review first, most frequent first)")

    for name, data in datasets.items():
        mentions = build_mentions(data, uri_map)
        out = os.path.join(args.output_folder, f"entity_mentions_{name}.jsonl")
        write_jsonL(mentions, out)
        bad = sum(m["mapping_status"] in ("needs_review", "unverified") for m in mentions)
        print(f"{name}: {len(mentions)} entity mentions, {bad} with an unreviewed mapping -> {out}")


if __name__ == "__main__":
    main()
