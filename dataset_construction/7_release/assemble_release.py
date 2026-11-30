# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the GO-KGC dataset from its inputs and assemble the release folder for Zenodo.

From the working folder the dataset was made in (data_preparation/, prompt_preparation/,
data_final/, evaluation/hierarchy.xml):

    python dataset_construction/7_release/assemble_release.py --root ~/GO_KGC \
        --gpt_answers <folder of <split>_prompts_gpt-6-luna_responses.jsonl> \
        --dbpedia data/dbo.ttl --out GO-KGC-dataset-v1.0

From a downloaded release, to check it (it holds every input except the DBpedia file):

    python dataset_construction/7_release/assemble_release.py --release GO-KGC-dataset-v1.0 \
        --dbpedia data/dbo.ttl --out rebuilt/

Every offline stage is run again, and its result must equal the stored file byte for byte,
or the script stops. From a release, the rebuilt folder is then compared with the release
file by file.

  1 ontology        align_ontology.py           OSKGC ontologies + DBpedia -> classes/, relations/, alignments/
  2 datapoints      build_datapoints.py         OSKGC data -> one record per text
  3 entity links    check_entity_links.py apply the review decisions -> checked datapoints, changes.csv
  4 anchors         finalize_annotations.py     the reviewed annotations -> final anchors
  5 extraction      compile_extraction_prompts.py + fix_relation_name.py -> data + extraction prompts
  6 linking         add_links_to_data.py, compile_linking_prompts.py, sample_linking_train.py
  7 release         build_release.py, convert_kb.py, prepare_data.py, check_dataset.py

Online steps are not repeated; their outputs are released and used as inputs: the GPT-6-luna
anchor answers, the DBpedia -> Wikipedia/Wikidata mapping (with its manual overrides), the
Wikipedia search results and candidate lists, and the candidate descriptions. The human
decisions (entity-link review, anchor review) are released as they were saved.

The DBpedia file is dbo-snapshots.ttl from
https://raw.githubusercontent.com/dbpedia/ontology-tracker/master/databus/dbpedia/ontology/dbo-snapshots/dbo-snapshots.ttl
(not redistributed; checked by its SHA-256, since the file on GitHub can change).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
REPO = STAGES.parent
SPLITS = ("train", "dev", "test")
DBO_SHA256 = "98ef886d4c638759f25983d650fc108076ad0a6505eb1cb129ed02f66fe62d21"   # dbo-snapshots.ttl used
VERSION = "1.0"


WORK = None          # the work folder: every stage runs in it, with paths relative to it


def run(*cmd, cwd=None):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"FAILED ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def py(script, *args, cwd=None):
    """A stage script, run in the work folder with the paths inside it made relative, so the
    reports it writes record the same paths whatever the folders are called."""
    rel = lambda x: x.relative_to(WORK).as_posix() if isinstance(x, Path) and WORK and x.is_relative_to(WORK) else x
    return run(sys.executable, script, *map(rel, args), cwd=cwd or WORK)


def stage_inputs(P, W, dbpedia):
    """Links in W/in/ to the inputs the stage scripts read, under the same names whether they
    come from the working folder or a release; returns P pointing to them."""
    S, inp = dict(P), W / "in"

    def link(src, name):
        dst = inp / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(Path(src).resolve(), dst)
        return dst
    S["dbpedia"] = link(dbpedia, "dbo.ttl")
    S["oskgc"] = link(P["oskgc"], "oskgc")
    S["link_decisions"] = link(P["link_decisions"], "links_review_decisions.csv")
    S["reviewed"] = {**P["reviewed"], **{k: link(P["reviewed"][k], f"reviewed/{k}.jsonl") for k in ("train", "test", "dev_second_pass")}}
    S["candidates"] = {s: link(P["candidates"][s], f"candidates/candidates_{s}.jsonl") for s in SPLITS}
    S["descriptions"] = link(P["descriptions"], "candidate_descriptions.json")
    S["uri_map"] = link(P["uri_map"], "dbpedia_uri_to_wikipedia.json")
    S["mentions"] = {s: link(P["mentions"][s], f"mentions/entity_mentions_{s}.jsonl") for s in SPLITS}
    return S


def same(a, b, what):
    if Path(a).read_bytes() != Path(b).read_bytes():
        sys.exit(f"FAILED: rebuilt {what} ({a}) differs from the stored one ({b})")
    print(f"  ok  {what}: identical", flush=True)


def copy(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.exists():
        sys.exit(f"missing input: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.orig"))
    else:
        shutil.copy2(src, dst)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


CROISSANT_CONTEXT = {
    "@language": "en", "@vocab": "https://schema.org/", "citeAs": "cr:citeAs", "column": "cr:column",
    "conformsTo": "dct:conformsTo", "cr": "http://mlcommons.org/croissant/", "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"}, "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/", "equivalentProperty": "cr:equivalentProperty", "examples": {"@id": "cr:examples", "@type": "@json"}, "extract": "cr:extract",
    "field": "cr:field", "fileProperty": "cr:fileProperty", "fileObject": "cr:fileObject", "fileSet": "cr:fileSet",
    "format": "cr:format", "includes": "cr:includes", "isLiveDataset": "cr:isLiveDataset", "jsonPath": "cr:jsonPath",
    "key": "cr:key", "md5": "cr:md5", "parentField": "cr:parentField", "path": "cr:path", "recordSet": "cr:recordSet",
    "references": "cr:references", "regex": "cr:regex", "repeated": "cr:repeated", "replace": "cr:replace", "samplingRate": "cr:samplingRate",
    "sc": "https://schema.org/", "separator": "cr:separator", "source": "cr:source", "subField": "cr:subField",
    "transform": "cr:transform"}


def write_croissant(O):
    """croissant.json (MLCommons Croissant 1.0): the dataset's metadata, its main files with
    their SHA-256, and one record set per split of data/."""
    files = [("data/train.jsonl", "application/jsonlines"), ("data/dev.jsonl", "application/jsonlines"),
             ("data/test.jsonl", "application/jsonlines"), ("kb/entities.json", "application/json"),
             *((f"candidates/candidates_{s}.jsonl", "application/jsonlines") for s in SPLITS),
             *((f"prompts/extraction/{s}.jsonl", "application/jsonlines") for s in SPLITS),
             *((f"prompts/linking/{s}.jsonl", "application/jsonlines") for s in SPLITS),
             *((f"documents/{s}/documents_source.jsonl", "application/jsonlines") for s in SPLITS)]
    fid = lambda path: path.replace("/", "-").replace(".", "-")
    dist = [{"@type": "cr:FileObject", "@id": fid(f), "name": f, "contentUrl": f, "encodingFormat": fmt,
             "sha256": sha256(O / f)} for f, fmt in files]
    fields = [("index", "the text's ID, <category>_<split>_<n>", "index", None),         # JSON Lines: one column per key
              ("input_text", "the text", "input_text", None),
              ("category", "the OSKGC category, <size>_<domain>", "ontology", "category")]
    # the nested fields (ontology, anchors, triplets, entities, provenance) are described in README.md
    record_sets = [{"@type": "cr:RecordSet", "@id": s, "name": s, "description": f"The {s} split: one record per text. Each record also holds its ontology, anchors, "
                                                  f"triplets, entities and provenance (nested JSON; see README.md).",
                    "field": [{"@type": "cr:Field", "@id": f"{s}/{n}", "name": n, "description": d, "dataType": "sc:Text",
                               "source": {"fileObject": {"@id": fid(f"data/{s}.jsonl")}, "extract": {"column": col},
                                          **({"transform": {"jsonPath": jp}} if jp else {})}}
                              for n, d, col, jp in fields]} for s in SPLITS]
    meta = {"@context": CROISSANT_CONTEXT, "@type": "sc:Dataset", "conformsTo": "http://mlcommons.org/croissant/1.0",
            "name": "GO-KGC", "version": VERSION,
            "description": "Grounded, ontology-based knowledge graph construction from text: 10,171 English texts "
                           "(from OSKGC/WebNLG) with gold triples under DBpedia-aligned ontologies, every subject, "
                           "relation and object grounded in a text span, and every entity linked to DBpedia, "
                           "Wikipedia and Wikidata per mention.",
            "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/", "url": "https://doi.org/<ZENODO DOI>",
            "citeAs": "Polat, F., Tiddi, I., Groth, P.: GO-KGC: Grounded, Ontology-based Knowledge Graph Construction "
                      "with Small, Locally Deployable Language Models. ESWC 2027 (submitted).",
            "creator": [{"@type": "sc:Person", "name": n, "affiliation": {"@type": "sc:Organization", "name": o}}
                        for n, o in (("Fina Polat", "University of Amsterdam"), ("Ilaria Tiddi", "Vrije Universiteit Amsterdam"),
                                     ("Paul Groth", "University of Amsterdam"))],
            "keywords": ["knowledge graph construction", "ontology-based information extraction", "entity linking",
                         "grounding", "DBpedia", "Wikidata"],
            "isBasedOn": "https://doi.org/10.5281/zenodo.15297020",
            "distribution": dist, "recordSet": record_sets}
    (O / "croissant.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def inputs(a):
    """Where each input is: in the working folder (--root) or in a release (--release).
    The stored_* entries are what the rebuild is compared with (None: not there)."""
    if a.release:
        R = a.release.resolve()
        A, M = R / "annotation", R / "annotation" / "wikipedia_mapping"
        return {
            "oskgc": R / "sources/oskgc",
            "link_decisions": A / "entity_links/links_review_decisions.csv",
            "link_files": [A / "entity_links" / f for f in ("links_review.csv", "links_review_decisions.csv", "links_review.html")],
            "stored_changes": A / "entity_links/changes.csv", "link_changes_md": A / "entity_links/link_changes.md",
            "stored_checked": None,
            "reviewed": {"train": A / "anchors/reviewed/train.jsonl", "test": A / "anchors/reviewed/test.jsonl",
                         "dev": A / "anchors/reviewed/dev.jsonl", "dev_second_pass": A / "anchors/reviewed/dev_second_pass.jsonl"},
            "stored_anchors": {s: A / f"anchors/final/{s}.jsonl" for s in SPLITS},
            "anchor_prompts": A / "anchors/prompts", "descriptions_json": A / "anchors/descriptions.json",
            "gpt": {s: A / f"anchors/gpt-6-luna_answers/{s}.jsonl" for s in SPLITS},
            "checked_anchors": {s: A / f"anchors/checked/{s}.jsonl" for s in SPLITS},
            "review_pages": sorted((A / "anchors/review_pages").glob("*.html")),
            "anchor_notes": R / "reports/anchors",
            "stored_full": None, "stored_prompts": {s: R / f"prompts/extraction/{s}.jsonl" for s in SPLITS},
            "uri_map": M / "dbpedia_uri_to_wikipedia.json",
            "mapping_files": {f: M / f for f in ("dbpedia_uri_to_wikipedia.json", "overrides.tsv", "needs_review.tsv",
                                                 "dbpedia_cache.json", "search_cache.json")},
            "mentions": {s: M / f"entity_mentions_{s}.jsonl" for s in SPLITS},
            "candidates": {s: R / f"candidates/candidates_{s}.jsonl" for s in SPLITS},
            "descriptions": R / "kb/entities.json",
            "stored_linking": {s: R / f"prompts/linking/{s}.jsonl" for s in SPLITS},
            "stored_train_sample": R / "prompts/linking/train_sampled.jsonl",
            "recall": R / "reports/linking/candidate_recall.json", "cand_report": R / "reports/linking/candidates_report.txt",
            "hierarchy_xml": R / "ontology/hierarchy.xml", "stats": R / "reports/STATS.md"}
    DP, PP = a.root / "data_preparation", a.root / "prompt_preparation"
    AN, LK = PP / "anchoring", PP / "linking"
    G, M = AN / "GPT_anchor_annotation", LK / "wiki_maps"
    return {
        "oskgc": DP / "oskgc_benchmark",
        "link_decisions": DP / "links_review_decisions.csv",
        "link_files": [DP / f for f in ("links_review.csv", "links_review_decisions.csv", "links_review.html")],
        "stored_changes": DP / "datapoints_checked/changes.csv", "link_changes_md": DP / "datapoints_checked/link_changes.md",
        "stored_checked": DP / "datapoints_checked",
        "reviewed": {"train": G / "reviewed/train_annotated_reviewed.jsonl", "test": G / "reviewed/test_annotated_reviewed.jsonl",
                     "dev": G / "reviewed/dev_annotated_reviewed.jsonl",      # both passes; the first 990 lines are pass 1
                     "dev_second_pass": G / "reviewed/dev_annotated_problems_reviewed.jsonl"},
        "stored_anchors": {s: G / f"finalized/{s}_annotated_final.jsonl" for s in SPLITS},
        "anchor_prompts": AN / "anchoring_prompts", "descriptions_json": AN / "descriptions.json",
        "gpt": {s: a.gpt_answers / f"{s}_prompts_gpt-6-luna_responses.jsonl" for s in SPLITS},
        "checked_anchors": {s: G / f"flagged/{s}_annotated.jsonl" for s in SPLITS},
        "review_pages": sorted(AN.glob("*_review.html")),
        "anchor_notes": G / "finalized/notes",
        "stored_full": {s: a.root / f"data_final/{s}_full.jsonl" for s in SPLITS}, "stored_prompts": None,
        "uri_map": M / "dbpedia_uri_to_wikipedia.json",
        "mapping_files": {**{f: M / f for f in ("dbpedia_uri_to_wikipedia.json", "overrides.tsv", "needs_review.tsv",
                                                "dbpedia_cache.json")},
                          "search_cache.json": LK / "candidates/search_cache_mention.json"},
        "mentions": {s: M / f"entity_mentions_{s}_full.jsonl" for s in SPLITS},
        "candidates": {s: LK / f"candidates/candidates_{s}_full.jsonl" for s in SPLITS},
        "descriptions": LK / "candidates/cand_descriptions_wp.json",
        "stored_linking": {s: LK / f"linking_prompts/{s}_linking_messages.jsonl" for s in SPLITS},
        "stored_train_sample": LK / "sampled_prompts/train_linking_sampled.jsonl",
        "recall": LK / "candidates/recall_summary_mention.json", "cand_report": LK / "candidates/report.txt",
        "hierarchy_xml": a.root / "evaluation/hierarchy.xml", "stats": DP / "STATS.md"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", type=Path, help="the working folder the dataset was made in")
    src.add_argument("--release", type=Path, help="a release folder, to rebuild it and compare")
    ap.add_argument("--gpt_answers", type=Path, help="with --root: folder of <split>_prompts_gpt-6-luna_responses.jsonl")
    ap.add_argument("--dbpedia", required=True, type=Path, help="dbo-snapshots.ttl (checked by its SHA-256)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=Path("build"))
    a = ap.parse_args()
    if a.root and not a.gpt_answers:
        ap.error("--root needs --gpt_answers")
    if not a.dbpedia.is_file():
        ap.error(f"--dbpedia: no file {a.dbpedia} (the DBpedia ontology, dbo-snapshots.ttl; e.g. data/dbo.ttl)")
    if a.release and not (a.release / "SHA256SUMS").is_file():
        ap.error(f"--release: {a.release} is not an unpacked release (no SHA256SUMS in it)")
    P = inputs(a)
    W, O = a.work.resolve(), a.out.resolve()
    if a.release and O == a.release.resolve():
        ap.error("--out must not be the release folder itself")
    for d in (W, O):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    global WORK
    WORK = W
    P = stage_inputs(P, W, a.dbpedia)
    if sha256(a.dbpedia) != DBO_SHA256:
        print(f"WARNING: {a.dbpedia} is not the DBpedia ontology file the dataset was built with "
              f"(SHA-256 {DBO_SHA256}); stage 1 may differ", flush=True)

    print("1 ontology", flush=True)
    # Twice: with DBpedia's spelling of labels (youthClub) for the released ontology and documents,
    # and with the original labels (youthclub) for the data chain, which the anchor review was done
    # on; stage 5 then renames the relation in the data, as was done when the dataset was made.
    for out, extra in (("alignment", []), ("alignment_original_labels", ["--keep_labels"])):
        py(STAGES / "1_ontology/align_ontology.py", "--ontologies", P["oskgc"] / "ontology/rdf",
           "--hierarchy", P["oskgc"] / "hierarchy.ttl", "--dbpedia", P["dbpedia"], "--out_dir", W / out,
           "--union_domain_range", "--literal_relations", STAGES / "1_ontology/literal_relations.txt",
           "--class_corrections", STAGES / "1_ontology/class_corrections.txt", *extra)

    print("2 datapoints", flush=True)
    py(STAGES / "2_datapoints/build_datapoints.py", "--data", *(P["oskgc"] / "data_rdf" / s for s in ("dev", "train", "test")),
       "--classes", W / "alignment_original_labels/classes", "--relations", W / "alignment_original_labels/relations",
       "--alignments", W / "alignment_original_labels/alignments", "--out_dir", W / "datapoints")

    print("3 entity links", flush=True)
    py(STAGES / "3_entity_links/check_entity_links.py", "apply", "--datapoints", *(W / "datapoints" / s for s in ("dev", "train", "test")),
       "--review", P["link_decisions"], "--out_dir", W / "datapoints_checked")
    same(W / "datapoints_checked/changes.csv", P["stored_changes"], "entity-link changes")
    if P["stored_checked"]:
        for s in SPLITS:
            for f in sorted((P["stored_checked"] / s).glob("*.jsonl")):
                if f.read_bytes() != (W / "datapoints_checked" / s / f.name).read_bytes():
                    sys.exit(f"FAILED: rebuilt checked datapoints {s}/{f.name} differ from the stored ones")
            print(f"  ok  {s} checked datapoints: identical", flush=True)

    print("4 anchors", flush=True)
    for s in ("train", "test"):
        py(STAGES / "4_anchors/finalize_annotations.py", P["reviewed"][s], W / f"anchors_{s}", "--gold", W / "datapoints_checked" / s)
        (W / "anchors").mkdir(exist_ok=True)
        final = next((W / f"anchors_{s}").glob("*_final.jsonl"))
        shutil.copy2(final, W / f"anchors/{s}_annotated_final.jsonl")
        same(W / f"anchors/{s}_annotated_final.jsonl", P["stored_anchors"][s], f"{s} anchors")
    # dev was reviewed in two passes: all records, then the records the first pass flagged
    dev_lines = P["reviewed"]["dev"].read_text(encoding="utf-8").splitlines(keepends=True)[:990]
    (W / "anchors_dev1").mkdir()
    (W / "anchors_dev1/dev_annotated_reviewed.jsonl").write_text("".join(dev_lines), encoding="utf-8")
    py(STAGES / "4_anchors/finalize_annotations.py", W / "anchors_dev1/dev_annotated_reviewed.jsonl", W / "anchors_dev1",
       "--gold", W / "datapoints_checked/dev")
    py(STAGES / "4_anchors/finalize_annotations.py", P["reviewed"]["dev_second_pass"], W / "anchors_dev2",
       "--gold", W / "datapoints_checked/dev")
    (W / "anchors/dev_annotated_final.jsonl").write_bytes(
        (W / "anchors_dev1/dev_annotated_final.jsonl").read_bytes() + next((W / "anchors_dev2").glob("*_final.jsonl")).read_bytes())
    same(W / "anchors/dev_annotated_final.jsonl", P["stored_anchors"]["dev"], "dev anchors")

    print("5 extraction prompts", flush=True)
    for s in SPLITS:
        py(STAGES / "5_extraction_prompts/compile_extraction_prompts.py", "--input", W / f"anchors/{s}_annotated_final.jsonl",
           "--schema-dir", W / "datapoints_checked" / s, "--schema-style", "grouped",
           "--output", W / f"full/{s}_full.jsonl", "--train-output", W / f"full/{s}_messages.jsonl")
    py(STAGES / "5_extraction_prompts/fix_relation_name.py", W / "full")      # youthclub -> youthClub, as in the ontology
    for s in SPLITS:
        if P["stored_full"]:
            same(W / f"full/{s}_full.jsonl", P["stored_full"][s], f"{s}_full.jsonl")
        if P["stored_prompts"]:
            same(W / f"full/{s}_messages.jsonl", P["stored_prompts"][s], f"{s} extraction prompts")

    print("6 linking", flush=True)
    py(STAGES / "6_linking/add_links_to_data.py", "--input_files", *(W / f"full/{s}_full.jsonl" for s in SPLITS),
       "--uri_map", P["uri_map"], "--output_folder", W / "linked")
    for s in SPLITS:
        py(STAGES / "6_linking/compile_linking_prompts.py", "--candidates", P["candidates"][s],
           "--data", W / f"linked/{s}_full.jsonl", "--descriptions", P["descriptions"],
           "--output", W / f"linking/{s}_linking_messages.jsonl", "--shuffle-candidates", "--seed", "13")
        same(W / f"linking/{s}_linking_messages.jsonl", P["stored_linking"][s], f"{s} linking prompts")
    for s, target in (("train", 3000), ("dev", 500)):     # each split sampled with its own candidates file
        py(STAGES / "6_linking/sample_linking_train.py", "--linking", W / f"linking/{s}_linking_messages.jsonl",
           "--candidates", P["candidates"][s], "--descriptions", P["descriptions"],
           "--output", W / f"linking/{s}_linking_sampled.jsonl", "--target", str(target), "--max_per_entity", "3", "--seed", "13")
    same(W / "linking/train_linking_sampled.jsonl", P["stored_train_sample"], "train linking sample")

    print("7 release", flush=True)
    py(HERE / "build_release.py", "--data", *(W / f"full/{s}_full.jsonl" for s in SPLITS),
       "--mentions", *(P["mentions"][s] for s in SPLITS), "--anchored", W / "anchors",
       "--changes", W / "datapoints_checked/changes.csv", "--wiki_map", P["uri_map"],
       "--corrections", HERE / "release_corrections.json", "--out", O)
    for s in SPLITS:                                           # the prompts exactly as compiled (with category)
        copy(W / f"full/{s}_messages.jsonl", O / f"prompts/extraction/{s}.jsonl")
        py(REPO / "scripts/prepare_data.py", "--data", W / f"linked/{s}_full.jsonl", "--classes_dir", W / "alignment/classes",
           "--relations_dir", W / "alignment/relations", "--out_dir", O / "documents")
    py(HERE / "convert_kb.py", P["descriptions"], O / "kb/entities.json")

    print("  copying ontology, candidates, prompts, annotation, reports, sources", flush=True)
    for sub in ("classes", "relations", "alignments"):
        copy(W / "alignment" / sub, O / "ontology" / sub)
    for f in ("alignment_report.md", "alignment_report.csv", "hierarchy_report.md", "hierarchy_report.csv", "corrections_report.md"):
        copy(W / "alignment" / f, O / "reports/ontology" / f)
    copy(P["hierarchy_xml"], O / "ontology/hierarchy.xml")
    for f in ("literal_relations.txt", "class_corrections.txt"):
        copy(STAGES / "1_ontology" / f, O / "ontology/corrections" / f)
    for s in SPLITS:
        copy(P["candidates"][s], O / f"candidates/candidates_{s}.jsonl")
        copy(W / f"linking/{s}_linking_messages.jsonl", O / f"prompts/linking/{s}.jsonl")
    copy(P["recall"], O / "reports/linking/candidate_recall.json")
    copy(P["cand_report"], O / "reports/linking/candidates_report.txt")
    for s in ("train", "dev"):
        copy(W / f"linking/{s}_linking_sampled.jsonl", O / f"prompts/linking/{s}_sampled.jsonl")

    A = O / "annotation"
    copy(P["anchor_prompts"], A / "anchors/prompts")
    for s in SPLITS:
        copy(P["gpt"][s], A / f"anchors/gpt-6-luna_answers/{s}.jsonl")
        copy(P["checked_anchors"][s], A / f"anchors/checked/{s}.jsonl")
        copy(P["stored_anchors"][s], A / f"anchors/final/{s}.jsonl")
    copy(P["reviewed"]["train"], A / "anchors/reviewed/train.jsonl")
    copy(P["reviewed"]["test"], A / "anchors/reviewed/test.jsonl")
    (A / "anchors/reviewed/dev.jsonl").write_text("".join(dev_lines), encoding="utf-8")
    copy(P["reviewed"]["dev_second_pass"], A / "anchors/reviewed/dev_second_pass.jsonl")
    copy(P["descriptions_json"], A / "anchors/descriptions.json")
    for html in P["review_pages"]:
        copy(html, A / "anchors/review_pages" / html.name)
    for f in P["link_files"]:
        copy(f, A / "entity_links" / f.name)
    for f in ("changes.csv", "report.md"):
        copy(W / "datapoints_checked" / f, A / "entity_links" / f)
    copy(P["link_changes_md"], A / "entity_links/link_changes.md")
    for name, f in P["mapping_files"].items():
        copy(f, A / "wikipedia_mapping" / name)
    for s in SPLITS:
        copy(P["mentions"][s], A / f"wikipedia_mapping/entity_mentions_{s}.jsonl")
    copy(HERE / "release_corrections.json", A / "release_corrections.json")
    rejected = []                                             # the records rejected in the anchor review
    for s in SPLITS:
        for l in P["reviewed"][s].read_text(encoding="utf-8").splitlines()[:990 if s == "dev" else None]:
            r = json.loads(l)
            if (r.get("review") or {}).get("decision") == "rejected":
                rejected.append({"index": r["index"], "split": s, "input_text": r["input_text"],
                                 "issues": r.get("issues", []), "note": r["review"].get("note", "")})
    with open(A / "anchors/rejected.jsonl", "w", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    R = O / "reports"
    copy(P["stats"], R / "STATS.md")
    copy(W / "datapoints/report.md", R / "datapoints_report.md")
    copy(P["anchor_notes"], R / "anchors")
    copy(W / "full/reports", R / "extraction_prompts")
    copy(W / "linking/reports", R / "linking")
    copy(P["oskgc"], O / "sources/oskgc")
    docs = HERE / "release_files"                             # README.md (dataset card), LICENSE, CITATION.cff, ...
    for f in sorted(docs.glob("*")) if docs.is_dir() else []:
        copy(f, O / f.name)

    print("  checking the release", flush=True)
    out = py(HERE / "check_dataset.py", "--data", *(O / f"data/{s}.jsonl" for s in SPLITS),
             "--datapoints", W / "datapoints_checked", "--report", R / "check_report.md")
    print("  " + out.strip().splitlines()[-1], flush=True)

    write_croissant(O)
    manifest = {"name": "GO-KGC dataset", "version": VERSION, "dbpedia_ontology_sha256": sha256(a.dbpedia),
                "rejected_in_anchor_review": len(rejected), "summary": json.loads((O / "data/summary.json").read_text())}
    (O / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    sums = [f"{sha256(p)}  {p.relative_to(O).as_posix()}" for p in sorted(O.rglob("*")) if p.is_file()]
    (O / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in O.rglob("*") if p.is_file())
    print(f"done: {O} ({len(sums)} files, {size / 1e6:.0f} MB)")

    if a.release:                                             # the rebuilt release against the given one
        given = dict(l.split("  ", 1)[::-1] for l in (a.release / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l)
        built = dict(l.split("  ", 1)[::-1] for l in sums)
        missing, extra = sorted(set(given) - set(built)), sorted(set(built) - set(given))
        differ = sorted(f for f in set(given) & set(built) if given[f] != built[f])
        if missing or extra or differ:
            sys.exit(f"FAILED: the rebuilt release differs from {a.release}: {len(differ)} files differ "
                     f"{differ[:5]}, {len(missing)} missing {missing[:5]}, {len(extra)} extra {extra[:5]}")
        print(f"  ok  all {len(given)} files equal those of {a.release}")


if __name__ == "__main__":
    main()