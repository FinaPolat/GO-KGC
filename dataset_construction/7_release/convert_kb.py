# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""Convert the candidate descriptions (cand_descriptions_wp.json, or an earlier
kb/entities.json) into the GO-KGC knowledge-base format, the generic format any local KB can use (docs/local_kb.md):

    {"303": {"title": "Alabama",
             "short_description": "U.S. state",
             "long_description": "Alabama ( , AL-ə-BAM-ə) is a state in ...",
             "sameAs": ["https://en.wikipedia.org/?curid=303", "http://www.wikidata.org/entity/Q173"],
             "is_disambiguation": false}, ...}

The key is the entity's ID in the KB (here the Wikipedia page ID); the linker shows the
candidates under short display IDs and maps its answer back to this key. sameAs holds
the entity's IRIs in other KBs; the Wikipedia IRI uses the page ID (?curid=), which stays
valid when the page is renamed. Texts are copied unchanged, so the linking prompts are the
same as with the original file (checked with --check).

    python dataset_construction/7_release/convert_kb.py cand_descriptions_wp.json kb/entities.json --check
"""
import argparse
import json
import sys
from pathlib import Path

WIKIPEDIA = "https://en.wikipedia.org/?curid={}"
WIKIDATA = "http://www.wikidata.org/entity/{}"


def convert(entries):
    """{id: description} as the pipeline's loader reads it (either format) -> the KB format."""
    new = {}
    for pid, d in entries.items():
        same_as = [WIKIPEDIA.format(pid)] if str(pid).isdigit() else []
        if d.get("wikidata_id"):
            same_as.append(WIKIDATA.format(d["wikidata_id"]))
        new[str(pid)] = {"title": d.get("wikipedia_title", ""),
                         "short_description": d.get("short_description", ""),
                         "long_description": d.get("wikipedia_summary", ""),
                         "sameAs": same_as,
                         "is_disambiguation": bool(d.get("disambiguation"))}
    return new


def read(path):
    """cand_descriptions_wp.json or an earlier kb/entities.json, with the pipeline's loader."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from go_kgc.candidates import DictionarySource
    return DictionarySource.__new__(DictionarySource)._read(str(path))


def check(old_path, new_path):
    """Both files read by the pipeline's loader must give the same candidate descriptions."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from go_kgc.candidates import DictionarySource
    from go_kgc.prompts import format_candidates
    loader = DictionarySource.__new__(DictionarySource)        # the reader only, without the BM25 index
    a, b = loader._read(str(old_path)), loader._read(str(new_path))
    assert a.keys() == b.keys(), "different entry IDs"
    fields = ("wikipedia_title", "short_description", "wikipedia_summary", "wikidata_id", "disambiguation")
    diff = [k for k in a if any(a[k][f] != b[k][f] for f in fields)]
    ids = sorted(a)
    blocks_differ = sum(format_candidates(["1"], {"1": a[k]}, 300) != format_candidates(["1"], {"1": b[k]}, 300)
                        for k in ids)
    print(f"check: {len(a)} entries; fields differ in {len(diff)}; prompt candidate lines differ in {blocks_differ}")
    return not diff and not blocks_differ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="cand_descriptions_wp.json")
    ap.add_argument("output", help="e.g. kb/entities.json")
    ap.add_argument("--check", action="store_true", help="verify that the prompts stay identical")
    a = ap.parse_args()
    raw = json.loads(Path(a.input).read_text(encoding="utf-8"))
    new = convert(read(a.input))
    skipped = len(raw) - len(new)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(new, f, ensure_ascii=False, indent=1)
        f.write("\n")
    n_dis = sum(e["is_disambiguation"] for e in new.values())
    n_qid = sum(any("wikidata" in s for s in e["sameAs"]) for e in new.values())
    print(f"{len(new)} entities ({n_dis} disambiguation pages, {n_qid} with a Wikidata IRI); "
          f"{skipped} empty entries skipped -> {a.output}")
    if a.check and not check(a.input, a.output):
        sys.exit("check FAILED: the converted KB would change the prompts")


if __name__ == "__main__":
    main()
