"""
Add Wikipedia page IDs and Wikidata IDs to the dataset files.

Reads the final mapping written by map_dbpedia_to_wikipedia.py (manual fixes and per-record
decisions included) and writes a copy of each data file in which

  - every item in `entity_links` gets:
        wikipedia_pageid, wikidata_id, wikipedia_title, link_status
  - every anchor with anchor_type "entity" gets the same four fields, for the entity it refers
    to (pronouns included, resolved through the triplets as in entity_mentions_*.jsonl)

The keys in --drop_keys (default: completion, messages) are removed from every record. Nothing
else is changed, and the originals are not overwritten.

link_status: ok | manual | manual_nil | no_uri | not_in_map
NIL entities have wikipedia_pageid / wikidata_id = null.

Usage:
    python add_links_to_data.py \
        --input_files build/full/train_full.jsonl build/full/dev_full.jsonl build/full/test_full.jsonl \
        --uri_map build/wiki_maps/dbpedia_uri_to_wikipedia.json \
        --output_folder build/linked
"""
import os
import json
import argparse

FIELDS = ("wikipedia_pageid", "wikidata_id", "wikipedia_title")


def link_for(uri, record_index, uri_map):
    if not uri:
        return {"wikipedia_pageid": None, "wikidata_id": None, "wikipedia_title": None, "link_status": "no_uri"}
    e = uri_map.get(uri)
    if e is None:
        return {"wikipedia_pageid": None, "wikidata_id": None, "wikipedia_title": None, "link_status": "not_in_map"}
    e = e.get("per_record", {}).get(record_index, e)   # per-sentence decision wins (e.g. Labour_Party)
    return {**{k: e.get(k) for k in FIELDS}, "link_status": e.get("status")}


def annotate(record, uri_map):
    idx = record.get("index")
    label2link = {}
    for el in record.get("entity_links", []):
        link = link_for(el.get("URI"), idx, uri_map)
        el.update(link)
        label2link[el.get("entity_label")] = link

    # entity anchors: span -> canonical name (from the triplets) -> link
    span2label = {}
    for t in record.get("triplets", []):
        for side in ("subject", "object"):
            g = t.get(f"{side}_grounding") or {}
            if g.get("anchor_type") == "entity":
                span2label[json.dumps(g.get("span"))] = t.get(side)
    for a in record.get("anchors", []):
        if a.get("anchor_type") != "entity":
            continue
        label = span2label.get(json.dumps(a.get("span")))
        link = label2link.get(label)
        a.update(link if link else {"wikipedia_pageid": None, "wikidata_id": None,
                                    "wikipedia_title": None, "link_status": "no_uri"})
    return record


def main():
    p = argparse.ArgumentParser(description="Add Wikipedia/Wikidata IDs to the data files.")
    p.add_argument("--input_files", nargs="+", required=True)
    p.add_argument("--uri_map", default="wiki_maps/dbpedia_uri_to_wikipedia.json")
    p.add_argument("--output_folder", required=True)
    p.add_argument("--drop_keys", nargs="*", default=["completion", "messages"],
                   help="Top-level keys to remove from every record (default: completion messages). "
                        "Pass --drop_keys with nothing after it to keep all keys.")
    args = p.parse_args()

    with open(args.uri_map, encoding="utf-8") as f:
        uri_map = json.load(f)
    os.makedirs(args.output_folder, exist_ok=True)

    for path in args.input_files:
        out = os.path.join(args.output_folder, os.path.basename(path))
        if os.path.abspath(out) == os.path.abspath(path):
            raise SystemExit(f"Refusing to overwrite the original {path}; choose another --output_folder")
        n_rec, links, anchors, dropped = 0, {}, {}, {}
        with open(path, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                r = annotate(json.loads(line), uri_map)
                for k in args.drop_keys:
                    if k in r:
                        del r[k]
                        dropped[k] = dropped.get(k, 0) + 1
                n_rec += 1
                for el in r.get("entity_links", []):
                    links[el["link_status"]] = links.get(el["link_status"], 0) + 1
                for a in r.get("anchors", []):
                    if a.get("anchor_type") == "entity":
                        anchors[a["link_status"]] = anchors.get(a["link_status"], 0) + 1
                json.dump(r, fout, ensure_ascii=False)
                fout.write("\n")
        print(f"{path} -> {out}: {n_rec} records")
        print(f"  dropped keys:   {dropped or 'none'}")
        missing = [k for k in args.drop_keys if k not in dropped]
        if missing:
            print(f"  note: {missing} not found in any record")
        print(f"  entity_links:   {dict(sorted(links.items()))}")
        print(f"  entity anchors: {dict(sorted(anchors.items()))}")


if __name__ == "__main__":
    main()
