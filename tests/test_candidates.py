"""Tests of candidate generation and linking prompts.

    python tests/test_candidates.py                       # synthetic, no network

    # the application's prompts equal the training prompts (offline, from the caches);
    # the defaults are the files below, so `python tests/test_candidates.py equivalence` is enough
    python tests/test_candidates.py equivalence \\
        --data          build/full/dev_full.jsonl \\
        --search_cache  data/go-kgc/annotation/wikipedia_mapping/search_cache.json \\
        --descriptions  data/go-kgc/kb/entities.json \\
        --linking       data/go-kgc/prompts/linking/dev.jsonl

    # BM25 over a candidate dictionary against the Wikipedia search, on gold mentions
    python tests/test_candidates.py bm25 \\
        --dictionary    data/go-kgc/kb/entities.json \\
        --mentions      data/go-kgc/candidates/candidates_dev.jsonl

The equivalence check assumes the linking file was compiled with --shuffle-candidates
--seed 13 (as in the README); use --no-shuffle for a file compiled without it.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_kgc import candidates as C


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- synthetic

TEXT = "Philippe of Belgium is the leader of Belgium. It was founded in 1830."
TRIPLETS = [
    {"subject_grounding": {"anchor_text": "Belgium", "anchor_type": "entity", "span": [[37, 44]]},
     "subject": "Belgium", "subject_type": "Country",
     "relation_grounding": {"anchor_text": "leader", "anchor_type": "relation", "span": [[27, 33]]},
     "relation": "leader",
     "object_grounding": {"anchor_text": "Philippe of Belgium", "anchor_type": "entity", "span": [[0, 19]]},
     "object": "Philippe of Belgium", "object_type": "Royalty"},
    {"subject_grounding": {"anchor_text": "It", "anchor_type": "entity", "span": [[46, 48]]},
     "subject": "Belgium", "subject_type": "Country",
     "relation_grounding": {"anchor_text": "founded in", "anchor_type": "relation", "span": [[53, 63]]},
     "relation": "foundingYear",
     "object_grounding": {"anchor_text": "1830", "anchor_type": "literal", "span": [[64, 68]]},
     "object": "1830", "object_type": "xsd:gYear"},
]

WP_SEARCH = {"Belgium": [(3343, "Belgium", "Q31", False), (99, "Belgium (disambiguation)", None, True),
                         (4, "Flag of Belgium", "Q41", False)],
             "Philippe of Belgium": [(7, "Philippe of Belgium", "Q155004", False)]}
WP_DESC = {"3343": "Country in Western Europe", "4": "National flag", "7": "King of the Belgians",
           "99": ""}
WD_SEARCH = {"Belgium": [("Q31", "Belgium", "country in western Europe"),
                         ("Q123", "Belgium", "village in Wisconsin, United States"),
                         ("Q5", "Belgium", "Wikimedia disambiguation page")],
             "Philippe of Belgium": [("Q155004", "Philippe of Belgium", "King of the Belgians")]}


def fake_http(url, params, user_agent, timeout=30):
    if "wikidata" in url:
        return {"search": [{"id": q, "label": l, "description": d}
                           for q, l, d in WD_SEARCH.get(params["search"], [])]}
    if params.get("generator") == "search":
        hits = WP_SEARCH.get(params["gsrsearch"], [])
        return {"query": {"pages": [{"pageid": p, "title": t, "index": i + 1,
                                     "pageprops": {**({"wikibase_item": q} if q else {}),
                                                   **({"disambiguation": ""} if dis else {})}}
                                    for i, (p, t, q, dis) in enumerate(hits)]}}
    pages = []
    for pid in params["pageids"].split("|"):
        hit = next(h for hits in WP_SEARCH.values() for h in hits if str(h[0]) == pid)
        pages.append({"pageid": int(pid), "title": hit[1], "extract": f"{hit[1]} is a thing.",
                      "description": WP_DESC[pid],
                      "pageprops": {**({"wikibase_item": hit[2]} if hit[2] else {}),
                                    **({"disambiguation": ""} if hit[3] else {})}})
    return {"query": {"pages": pages}}


def synthetic():
    fails = []
    check = lambda ok, msg: ok or fails.append(msg)
    with mock.patch.object(C, "_http_get", fake_http), mock.patch.object(C.time, "sleep", lambda s: None), \
            tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # Wikipedia
        wp = C.WikipediaSource(d / "s.json", d / "desc.json")
        rows = C.linking_prompts("doc", TEXT, TRIPLETS, C.CandidateGenerator(wp))
        check([r["anchor_text"] for r in rows] == ["Philippe of Belgium", "Belgium", "It"],
              f"mentions: {[r['anchor_text'] for r in rows]} (the literal 1830 must not be linked)")
        it = rows[2]
        check(it["mention"] == "Belgium" and it["candidates"] == ["3343", "4"],
              f"pronoun mention: {it['mention']} {it['candidates']} (disambiguation page dropped)")
        check("[[It]] was founded" in it["messages"][1]["content"], "mention not marked")
        check(it["id_map"] == {"3343": "3343", "4": "4"}, "Wikipedia shown IDs are the page IDs")
        wp.save()
        wp2 = C.WikipediaSource(d / "s.json", d / "desc.json", offline=True)
        rows2 = C.linking_prompts("doc", TEXT, TRIPLETS, C.CandidateGenerator(wp2))
        check([r["messages"] for r in rows2] == [r["messages"] for r in rows], "caches not reused")
        check(wp2.stats["queries_cached"] == 2 and not wp2.stats["queries_missing_offline"],
              f"offline stats {dict(wp2.stats)}")

        # Wikidata
        wd = C.WikidataSource(d / "wd.json")
        rows = C.linking_prompts("doc", TEXT, TRIPLETS, C.CandidateGenerator(wd))
        b = rows[1]
        check(b["candidates"] == ["31", "123"] and b["id_map"] == {"31": "Q31", "123": "Q123"},
              f"Wikidata candidates {b['candidates']} {b['id_map']} (disambiguation item dropped)")
        check("ID: 31 | Belgium | country in western Europe" in b["messages"][1]["content"],
              "Wikidata candidate line")

        # combined: Q31 and Q155004 come from Wikipedia, Q123 is added from Wikidata
        comb = C.CombinedSource([C.WikipediaSource(), C.WikidataSource()])
        rows = C.linking_prompts("doc", TEXT, TRIPLETS, C.CandidateGenerator(comb))
        b = rows[1]
        check(b["candidate_ids"] == ["3343", "4", "Q123"],
              f"combined candidates {b['candidate_ids']} (Q31 must not appear twice)")

        # dictionary + BM25
        dic = {"3343": {"wikipedia_title": "Belgium", "short_description": "Country in Western Europe",
                        "wikipedia_summary": "Belgium is a country.", "wikidata_id": "Q31"},
               "4": {"wikipedia_title": "Flag of Belgium", "short_description": "National flag",
                     "wikipedia_summary": "The flag of Belgium has three bands."},
               "8": {"wikipedia_title": "Belgium, Wisconsin", "short_description": "Village",
                     "wikipedia_summary": "Belgium is a village in Wisconsin."},
               "7": {"wikipedia_title": "Philippe of Belgium", "short_description": "King of the Belgians",
                     "wikipedia_summary": "Philippe is the King of the Belgians."},
               "11": {"wikipedia_title": "Labour Party (UK)", "short_description": "British party",
                      "wikipedia_summary": "The Labour Party is a political party."},
               "12": {"wikipedia_title": "Labour Party (Argentina)", "short_description": "Argentine party",
                      "wikipedia_summary": "The Labour Party of Argentina."},
               "13": {"wikipedia_title": "Labour", "short_description": "Work",
                      "wikipedia_summary": "Labour party labour party labour labour."},
               "99": None}
        (d / "dict.json").write_text(json.dumps(dic))
        ds = C.DictionarySource(str(d / "dict.json"))
        check(ds.ranked("Belgium")[0] == "3343", f"BM25 Belgium: {ds.ranked('Belgium')}")
        check(set(ds.ranked("Labour Party")[:2]) == {"11", "12"},
              f"exact title before qualifier first: {ds.ranked('Labour Party')}")
        rows = C.linking_prompts("doc", TEXT, TRIPLETS, C.CandidateGenerator(ds))
        check(rows[0]["candidates"][0] == "7", "dictionary prompt")
        # dictionary with non-numeric keys, as JSONL
        (d / "kb.jsonl").write_text("\n".join(json.dumps(x) for x in [
            {"id": "http://ex.org/kb/Belgium", "label": "Belgium", "description": "A country",
             "aliases": ["Kingdom of Belgium"]},
            {"id": "http://ex.org/kb/Philippe", "label": "King Philippe", "description": "A king",
             "aliases": ["Philippe of Belgium"]}]))
        kb = C.DictionarySource(str(d / "kb.jsonl"))
        rows = C.linking_prompts("doc", TEXT, TRIPLETS, C.CandidateGenerator(kb))
        r0 = rows[0]
        check(r0["candidate_ids"][0] == "http://ex.org/kb/Philippe" and r0["candidates"][0].isdigit()
              and r0["id_map"][r0["candidates"][0]] == "http://ex.org/kb/Philippe",
              f"alias match / numeric shown IDs: {r0['candidate_ids']} {r0['candidates']}")
        check(C.display_ids(["5", "Q5", "x"])[:2] == ["5", "6"], "shown IDs unique within a list")

    for f in fails:
        print("FAIL:", f)
    print("PASS" if not fails else "FAIL")
    return not fails


# ---------------------------------------------------------------- on the user's files

def equivalence(a):
    gold = {r["mention_id"]: r for r in read_jsonl(a.linking)}
    gen = C.CandidateGenerator(C.WikipediaSource(a.search_cache, a.descriptions, offline=True))
    n = same = cand_same = 0
    missing, extra, examples = 0, 0, []
    seen = set()
    for r in read_jsonl(a.data):
        for row in C.linking_prompts(r["index"], r["input_text"], r.get("triplets", []), gen,
                                     shuffle=not a.no_shuffle, seed=a.seed):
            g = gold.get(row["mention_id"])
            if g is None:
                extra += 1
                continue
            seen.add(row["mention_id"])
            n += 1
            same += row["messages"] == g["messages"]
            cand_same += row["candidates"] == [str(c) for c in g["candidates"]]
            if row["messages"] != g["messages"] and len(examples) < 5:
                examples.append(row["mention_id"])
    missing = len(set(gold) - seen)
    print(f"mentions compared: {n}; identical prompts: {same}; identical candidate lists: {cand_same}")
    print(f"in the linking file but not built: {missing}; built but not in the linking file: {extra}")
    print(f"source stats: {dict(gen.source.stats)}")
    for e in examples:
        print("  differs:", e)
    ok = same == n == len(gold) and not extra
    print("PASS" if ok else "FAIL")
    return ok


def bm25(a):
    ds = C.DictionarySource(a.dictionary)
    rows = [r for r in read_jsonl(a.mentions) if r.get("gold_pageid") is not None]
    ks = (1, 5, 10, 20, 50)
    hit_bm, hit_wp = {k: 0 for k in ks}, {k: 0 for k in ks}
    for r in rows:
        ranked = ds.ranked(r.get("mention") or r["anchor_text"])
        gold = str(r["gold_pageid"])
        rank_bm = ranked.index(gold) + 1 if gold in ranked else None
        for k in ks:
            hit_bm[k] += rank_bm is not None and rank_bm <= k
            hit_wp[k] += r.get("gold_rank") is not None and r["gold_rank"] <= k
    n = max(len(rows), 1)
    print(f"{len(ds.ids)} dictionary entries; {len(rows)} linkable mentions")
    print("  Wikipedia search " + "  ".join(f"R@{k}: {hit_wp[k] / n:.3f}" for k in ks))
    print("  BM25 dictionary  " + "  ".join(f"R@{k}: {hit_bm[k] / n:.3f}" for k in ks))
    print("  (the dictionary holds every candidate the search returned for these mentions, so "
          "BM25 searches a far smaller collection than Wikipedia)")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="synthetic", choices=["synthetic", "equivalence", "bm25"])
    # defaults: the dataset release in data/go-kgc/ and the rebuild in build/ (from the repo root)
    R = "data/go-kgc/"
    ap.add_argument("--data", default="build/full/dev_full.jsonl")
    ap.add_argument("--search_cache", default=R + "annotation/wikipedia_mapping/search_cache.json")
    ap.add_argument("--descriptions", default=R + "kb/entities.json")
    ap.add_argument("--linking", default=R + "prompts/linking/dev.jsonl")
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dictionary", default=R + "kb/entities.json")
    ap.add_argument("--mentions", default=R + "candidates/candidates_dev.jsonl")
    a = ap.parse_args()
    need = {"equivalence": ["data", "search_cache", "descriptions", "linking"],
            "bm25": ["dictionary", "mentions"]}.get(a.mode, [])
    missing = [f"--{k} {getattr(a, k)}" for k in need if not Path(getattr(a, k)).is_file()]
    if missing:
        hint = " (build/full/ is written by dataset_construction/7_release/assemble_release.py)" \
            if any("build/" in m for m in missing) else ""
        ap.error("file not found: " + ", ".join(missing) + hint)
    ok = {"synthetic": synthetic, "equivalence": lambda: equivalence(a), "bm25": lambda: bm25(a)}[a.mode]()
    sys.exit(0 if ok else 1)