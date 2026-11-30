"""
Generate Wikipedia candidates (page ID + Wikidata ID) for every entity mention, and measure
how often the gold entity is among them (recall@k).

Input:  build/wiki_maps/entity_mentions_<split>.jsonl  (written by map_dbpedia_to_wikipedia.py)
Output (in --output_folder):
    candidates_<split>.jsonl     one row per mention: the mention row + query, candidates,
                                 candidate_qids, gold_rank
    search_cache_<query_field>.json   query -> candidates (makes reruns and resuming free)
    recall_summary.json          recall@k per split

Each distinct query string is searched only once, however often it occurs.

Usage:
    python generate_wikipedia_candidates.py \
        --mention_files build/wiki_maps/entity_mentions_train_full.jsonl build/wiki_maps/entity_mentions_dev_full.jsonl \
                        build/wiki_maps/entity_mentions_test_full.jsonl \
        --output_folder candidates --num_candidates 50
"""
import os
import json
import time
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

API = "https://{lang}.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "WikipediaCandidateFetcher/2.0 (contact: your_email@example.com)"}
KS = [1, 5, 10, 20, 50]


def read_jsonL(file):
    with open(file, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonL(data, file):
    with open(file, "w", encoding="utf-8") as f:
        for line in data:
            json.dump(line, f, ensure_ascii=False)
            f.write("\n")


def search_wikipedia(query, limit=50, fuzzy=False, lang="en", tries=4):
    """
    Full-text search. Returns a ranked list of
    {"pageid", "title", "wikidata_id", "disambiguation"}, or None if every attempt failed
    (None is not cached, so a rerun tries again).
    """
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{query}~" if fuzzy else query,
        "gsrlimit": limit,
        "gsrnamespace": 0,                          # articles only
        "prop": "pageprops",
        "ppprop": "wikibase_item|disambiguation",   # Wikidata ID + disambiguation marker
        "format": "json",
        "formatversion": 2,
    }
    for attempt in range(tries):
        try:
            r = requests.get(API.format(lang=lang), params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:                # rate limited: wait longer
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                # e.g. a query the search syntax cannot parse: no point retrying
                print(f"\nAPI error for {query!r}: {data['error'].get('info')}")
                return []
            pages = data.get("query", {}).get("pages", [])
            pages.sort(key=lambda p: p.get("index", 0))   # 'index' = search rank
            return [{
                "pageid": p["pageid"],
                "title": p["title"],
                "wikidata_id": p.get("pageprops", {}).get("wikibase_item"),
                "disambiguation": "disambiguation" in p.get("pageprops", {}),
            } for p in pages if "pageid" in p]
        except Exception as e:
            if attempt == tries - 1:
                print(f"\nFailed for {query!r}: {e}")
            time.sleep(3 * (attempt + 1))
    return None


def run_searches(queries, cache_file, limit, fuzzy, workers):
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            cache = json.load(f)
        # a cache made with fewer candidates is not good enough
        cache = {q: c for q, c in cache.items() if c.get("limit", 0) >= limit}
    todo = [q for q in queries if q not in cache]
    print(f"{len(queries)} distinct queries, {len(queries) - len(todo)} cached, {len(todo)} to search")

    lock, done, failed = threading.Lock(), 0, 0

    def save():
        tmp = cache_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, cache_file)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(search_wikipedia, q, limit, fuzzy): q for q in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Searching Wikipedia"):
            q, res = futures[fut], fut.result()
            with lock:
                if res is None:
                    failed += 1
                else:
                    cache[q] = {"limit": limit, "candidates": res}
                done += 1
                if done % 200 == 0:
                    save()
    save()
    if failed:
        print(f"{failed} queries failed; rerun the same command to retry only those")
    return cache


def recall_table(rows):
    """recall@k over mentions that have a gold page ID (NIL mentions are excluded)."""
    def table(sub):
        n = len(sub)
        if not n:
            return {"mentions": 0}
        out = {"mentions": n}
        for k in KS:
            out[f"R@{k}"] = round(sum(r["gold_rank"] is not None and r["gold_rank"] <= k for r in sub) / n, 4)
        return out

    linkable = [r for r in rows if r.get("gold_pageid") is not None]
    return {
        "all": table(linkable),
        "coreferent": table([r for r in linkable if r.get("is_coreferent")]),
        "not_coreferent": table([r for r in linkable if not r.get("is_coreferent")]),
        "excluded_nil_mentions": len(rows) - len(linkable),
        "no_candidates_returned": sum(not r["candidates"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser(description="Generate Wikipedia candidates for entity mentions.")
    p.add_argument("--mention_files", nargs="+", required=True,
                   help="entity_mentions_<split>.jsonl files from map_dbpedia_to_wikipedia.py")
    p.add_argument("--output_folder", default="candidates")
    p.add_argument("--num_candidates", type=int, default=50)
    p.add_argument("--query_field", default="mention", choices=["mention", "anchor_text"],
                   help="'mention' = coreference-resolved name (default); 'anchor_text' = text as written")
    p.add_argument("--fuzzy", action="store_true", help="Add the ~ fuzzy operator to every query")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel requests. Keep this small to be polite to Wikipedia.")
    args = p.parse_args()
    for k, v in vars(args).items():
        print(f"{k}: {v}")
    os.makedirs(args.output_folder, exist_ok=True)

    splits = {}
    for path in args.mention_files:
        name = os.path.splitext(os.path.basename(path))[0].replace("entity_mentions_", "")
        splits[name] = read_jsonL(path)
        print(f"Loaded {len(splits[name])} mentions from {path}")

    queries = sorted({(m.get(args.query_field) or "").strip()
                      for rows in splits.values() for m in rows} - {""})
    suffix = args.query_field + ("_fuzzy" if args.fuzzy else "")
    cache = run_searches(queries, os.path.join(args.output_folder, f"search_cache_{suffix}.json"),
                         args.num_candidates, args.fuzzy, args.workers)

    summary = {}
    for name, rows in splits.items():
        out_rows = []
        for m in rows:
            q = (m.get(args.query_field) or "").strip()
            cands = cache.get(q, {}).get("candidates", [])[:args.num_candidates]
            pids = [c["pageid"] for c in cands]
            gold = m.get("gold_pageid")
            out_rows.append({
                **m,
                "query": q,
                "candidates": pids,                                   # ranked Wikipedia page IDs
                "candidate_qids": [c["wikidata_id"] for c in cands],  # same order; None = no item
                "gold_rank": pids.index(gold) + 1 if gold in pids else None,   # 1-based
                "search_failed": q not in cache,
            })
        out = os.path.join(args.output_folder, f"candidates_{name}{'' if suffix == 'mention' else '_' + suffix}.jsonl")
        write_jsonL(out_rows, out)
        summary[name] = recall_table(out_rows)
        s = summary[name]["all"]
        print(f"\n{name}: {len(out_rows)} mentions -> {out}")
        print("  recall " + "  ".join(f"@{k}: {s.get(f'R@{k}', 0):.3f}" for k in KS)
              + f"  (over {s['mentions']} linkable mentions; {summary[name]['excluded_nil_mentions']} NIL excluded)")
        for part in ("coreferent", "not_coreferent"):
            t = summary[name][part]
            if t["mentions"]:
                print(f"  {part:<15}" + "  ".join(f"@{k}: {t[f'R@{k}']:.3f}" for k in KS) + f"  (n={t['mentions']})")

    with open(os.path.join(args.output_folder, f"recall_summary_{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
