"""
Build a dictionary of descriptions for all candidates: Wikipedia page ID -> title, intro text,
short description, Wikidata ID, disambiguation flag.

Changes compared to the earlier version:
  - collects and de-duplicates the page IDs of ALL candidate files first, then fetches each once
  - 20 pages per request: the API returns at most 20 intro extracts per request, so batches of
    50 silently left 30 summaries empty
  - follows API continuation, so no field is cut off
  - also stores the Wikidata ID and the Wikipedia short description
  - retries really happen (before, errors were caught inside the function, so @retry never fired)
  - resumes: pages already in the output file are not fetched again

Usage:
    python generate_wp_cand_descriptions.py \
        --cand_files candidates/candidates_train_full.jsonl candidates/candidates_dev_full.jsonl \
                     candidates/candidates_test_full.jsonl \
        --output_file candidates/cand_descriptions_wp.json
"""
import os
import json
import time
import argparse

import requests
from tqdm import tqdm

API = "https://{lang}.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "WikipediaCandidateFetcher/2.0 (contact: your_email@example.com)"}
BATCH = 20   # API maximum for intro extracts per request


def read_jsonL(file):
    with open(file, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(data, file):
    tmp = file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, file)


def fetch_batch(page_ids, lang="en", tries=4):
    """
    Returns {page_id (str): {...} or None if the page does not exist}, or None if every attempt
    failed (then nothing is stored and a rerun tries again).
    """
    base = {
        "action": "query",
        "pageids": "|".join(str(p) for p in page_ids),
        "prop": "extracts|pageprops|description",
        "exintro": 1,
        "explaintext": 1,
        "exlimit": "max",
        "ppprop": "wikibase_item|disambiguation",
        "format": "json",
        "formatversion": 2,
    }
    for attempt in range(tries):
        try:
            pages, cont = {}, {}
            while True:   # follow continuation until every field of every page is there
                r = requests.get(API.format(lang=lang), params={**base, **cont}, headers=HEADERS, timeout=30)
                if r.status_code == 429:
                    raise RuntimeError("rate limited")
                r.raise_for_status()
                data = r.json()
                if "error" in data:
                    raise RuntimeError(data["error"].get("info"))
                for p in data.get("query", {}).get("pages", []):
                    merged = pages.setdefault(str(p.get("pageid", "")), {})
                    for k, v in p.items():
                        if k == "pageprops":
                            merged.setdefault("pageprops", {}).update(v)
                        elif v not in (None, ""):
                            merged[k] = v
                if "continue" not in data:
                    break
                cont = data["continue"]
            out = {}
            for pid in map(str, page_ids):
                p = pages.get(pid)
                if not p or p.get("missing"):
                    out[pid] = None
                    continue
                props = p.get("pageprops", {})
                out[pid] = {
                    "wikipedia_title": p.get("title", ""),
                    "wikipedia_summary": p.get("extract", ""),
                    "short_description": p.get("description", ""),
                    "wikidata_id": props.get("wikibase_item"),
                    "disambiguation": "disambiguation" in props,
                }
            return out
        except Exception as e:
            if attempt == tries - 1:
                print(f"\nBatch failed ({page_ids[0]}…): {e}")
            time.sleep(5 * (attempt + 1))
    return None


def main():
    p = argparse.ArgumentParser(description="Fetch descriptions for all candidate pages.")
    p.add_argument("--cand_files", nargs="+", required=True,
                   help="Candidate files with a 'candidates' list of page IDs per row.")
    p.add_argument("--output_file", default="candidates/cand_descriptions_wp.json")
    p.add_argument("--lang", default="en")
    args = p.parse_args()
    for k, v in vars(args).items():
        print(f"{k}: {v}")
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    # 1) all distinct candidate page IDs over all files
    unique = set()
    for path in args.cand_files:
        rows = read_jsonL(path)
        for r in rows:
            unique.update(str(c) for c in r.get("candidates", []))
        print(f"{path}: {len(rows)} rows")
    print(f"Distinct candidate pages: {len(unique)}")

    # 2) resume from an earlier run
    desc = {}
    if os.path.exists(args.output_file):
        with open(args.output_file, encoding="utf-8") as f:
            desc = json.load(f)
    todo = sorted(unique - set(desc), key=int)
    print(f"{len(desc)} already fetched, {len(todo)} to fetch")

    # 3) fetch in batches of 20
    failed = 0
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    for n, batch in enumerate(tqdm(batches, desc="Fetching descriptions"), 1):
        res = fetch_batch(batch, args.lang)
        if res is None:
            failed += len(batch)
        else:
            desc.update(res)
        if n % 50 == 0:
            write_json(desc, args.output_file)
        time.sleep(0.1)
    write_json(desc, args.output_file)

    found = [v for k, v in desc.items() if k in unique and v]
    print(f"\nSaved {len(desc)} pages -> {args.output_file}")
    print(f"  missing pages (deleted since search): {sum(desc.get(k) is None for k in unique if k in desc)}")
    print(f"  empty summary: {sum(not v['wikipedia_summary'] for v in found)}")
    print(f"  disambiguation pages: {sum(v['disambiguation'] for v in found)}")
    print(f"  without Wikidata ID: {sum(not v['wikidata_id'] for v in found)}")
    if failed:
        print(f"  {failed} pages failed; rerun the same command to fetch only those")


if __name__ == "__main__":
    main()
