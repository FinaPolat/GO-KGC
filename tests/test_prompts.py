"""Check that go_kgc.prompts builds exactly the prompts of the training scripts.

    python tests/test_prompts.py --data build/full/dev_full.jsonl [--schema-style grouped]

--extraction_dir (default dataset_construction/5_extraction_prompts) holds the extraction
compile script; --linking_dir (default dataset_construction/6_linking) holds
compile_linking_prompts.py. --data is a full or annotated data file (index, input_text,
anchors, triplets with spans), such as build/full/<split>_full.jsonl of a rebuild
(dataset_construction/7_release/assemble_release.py); use the full file, which has each
category's schema.

1. SYSTEM_PROMPT and both templates are identical.
2. Extraction prompts are identical for every record: the training prompt (with the
   training copy of schema_verbalizer.py) against ours (with the copy next to
   prompts.py), so the two copies are compared too. If either copy is missing,
   both builders get the same stand-in schema block and the schema text is not
   compared (reported).
3. Linking prompts are identical for every gold entity mention, with made-up
   candidates and descriptions that exercise the description cutting.
4. entity_mentions() on the gold triplets gives the same mentions and entity types
   as the compile script's DataStore.
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_kgc import prompts as P


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stub_block(schema, style="grouped"):
    return f"[{style}] " + json.dumps(schema, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction_dir", default=str(Path(__file__).resolve().parents[1] / "dataset_construction" / "5_extraction_prompts"),
                    help="folder of the extraction compile script (default: dataset_construction/5_extraction_prompts)")
    ap.add_argument("--linking_dir", default=str(Path(__file__).resolve().parents[1] / "dataset_construction" / "6_linking"),
                    help="folder of compile_linking_prompts.py (default: dataset_construction/6_linking)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--schema-style", default="grouped")
    args = ap.parse_args()
    x_dir, l_dir = Path(args.extraction_dir), Path(args.linking_dir)
    records = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]

    ref_verbalizer = x_dir / "schema_verbalizer.py"
    our_verbalizer = Path(P.__file__).resolve().parent / "schema_verbalizer.py"
    if not ref_verbalizer.exists():      # the compile script imports go_kgc's verbalizer itself: one copy
        ref_verbalizer = our_verbalizer
    real_verbalizer = ref_verbalizer.exists() and our_verbalizer.exists()
    if real_verbalizer:
        # the training script imports `schema_verbalizer`: give it the training copy
        sys.modules["schema_verbalizer"] = load(ref_verbalizer, "schema_verbalizer")
        verbalize = load(our_verbalizer, "our_schema_verbalizer").verbalize_schema
    else:
        sys.modules["schema_verbalizer"] = types.SimpleNamespace(verbalize_schema=stub_block)
        verbalize = stub_block
    x_script = next(x_dir / n for n in ("compile_extraction_prompts.py", "compile_extraction_prompts_detailed_schema.py")
                    if (x_dir / n).exists())
    X = load(x_script, "ref_extraction")
    L = load(l_dir / "compile_linking_prompts.py", "ref_linking")

    failures = []
    check = lambda ok, msg: ok or failures.append(msg)

    # 1. constants
    check(P.SYSTEM_PROMPT == X.SYSTEM_PROMPT == L.SYSTEM_PROMPT, "SYSTEM_PROMPT differs")
    check(P.EXTRACTION_TEMPLATE.template == X.USER_PROMPT_TEMPLATE.template, "extraction template differs")
    check(P.LINKING_TEMPLATE.template == L.USER_PROMPT_TEMPLATE.template, "linking template differs")
    check((P.NONE_ANSWER, P.MARK_OPEN, P.MARK_CLOSE, P.TYPE_SEP) ==
          (L.NONE_ANSWER, L.MARK_OPEN, L.MARK_CLOSE, L.TYPE_SEP), "linking constants differ")

    # 2. extraction prompts
    n_x = n_schema = 0
    for r in records:
        schema = {k: r.get(k, []) for k in ("classes", "relations", "hierarchy")}
        ref = X.build_prompt(r["input_text"], schema, args.schema_style)
        ours = P.extraction_messages(r["input_text"], schema, args.schema_style,
                                     schema_block=verbalize(schema, style=args.schema_style))
        n_x += 1
        n_schema += bool(schema["classes"] or schema["relations"])
        check(ref == ours, f"extraction prompt differs: {r['index']}")

    # 3. linking prompts, made-up candidates
    descs = {
        "1": {"wikipedia_title": "Alpha (band)", "short_description": "British band",
              "wikipedia_summary": "Alpha is a band. " * 40},
        "2": {"wikipedia_title": "Alpha", "short_description": "",
              "wikipedia_summary": "Alpha is the first letter. It has a long history."},
        "3": {"wikipedia_title": "Alpha (disambiguation)", "disambiguation": True},
        "4": {"wikipedia_title": "Alpha Centauri", "short_description": "Star system.",
              "wikipedia_summary": ""},
    }
    row = {"candidates": [3, 1, 99, 2, 4], "candidate_qids": [None, "Q1", None, None, "Q4"]}
    check(L.select_candidates(row, descs, 10, False) ==
          P.select_candidates(row["candidates"], row["candidate_qids"], descs, 10, False),
          "select_candidates differs")
    cands, _ = P.select_candidates(row["candidates"], row["candidate_qids"], descs)
    block = P.format_candidates(cands, descs, 300)
    check(block == L.format_candidates(cands, descs, 300), "format_candidates differs")
    check(P.format_candidates([], descs) == L.format_candidates([], descs, 300), "empty candidates differ")

    n_l = 0
    for r in records:
        for a in r.get("anchors", []):
            if a.get("anchor_type") != "entity" or not a.get("span"):
                continue
            n_l += 1
            ref = L.build_prompt(L.mark_mention(r["input_text"], a["span"]), a["anchor_text"],
                                 "Some Name", "City / Place", block)
            ours = P.linking_messages(r["input_text"], a["span"], a["anchor_text"],
                                      "Some Name", "City / Place", block)
            check(ref == ours, f"linking prompt differs: {r['index']} {a['span']}")

    # 4. entity mentions from triplets
    tmp = Path(args.data)
    store = L.DataStore([str(tmp)])
    n_m = n_anchor = 0
    for r in records:
        ours = {json.dumps(m["span"]): m for m in P.entity_mentions(r.get("triplets", []))}
        ref_types = store.by_index[r["index"]]["types"]
        n_m += len(ours)
        n_anchor += sum(a.get("anchor_type") == "entity" for a in r.get("anchors", []))
        check(set(ours) == set(ref_types), f"mention spans differ: {r['index']}")
        for k, t in ref_types.items():
            check(k in ours and ours[k]["entity_type"] == t, f"entity type differs: {r['index']} {k}")

    print(f"[1] constants: {'ok' if not [f for f in failures if 'differ' in f and 'prompt' not in f] else 'DIFFER'}")
    print(f"[2] extraction prompts compared: {n_x}, {n_schema} with a schema"
          + (" (training and application copies of schema_verbalizer.py)" if real_verbalizer
             else " (a schema_verbalizer.py copy is missing: schema block stubbed in both)"))
    print(f"[3] linking prompts compared: {n_l}")
    print(f"[4] mentions from triplets: {n_m} (entity anchors in the data: {n_anchor})")
    for f in failures[:10]:
        print("   ", f)
    print("PASS" if not failures else f"FAIL ({len(failures)} differences)")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
