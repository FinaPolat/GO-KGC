"""Training data without some domains, for in-domain / out-of-domain experiments.

OSKGC's 57 categories are 19 WebNLG domains in three sizes (1_Airport, 2_Airport, 3_Airport);
a domain is held out with all its sizes. From the dataset's prompt files this writes:

  extraction/train.jsonl, dev.jsonl         the rows of the kept domains
  linking/train.jsonl, dev.jsonl            the mentions of the kept domains
  linking/train_sampled.jsonl (3,000)       re-sampled from the kept mentions with
  linking/dev_sampled.jsonl (500)           sample_linking_train.py and the release's
                                            settings, so the training mix stays as released
  split.json                                the domains, row counts, and how much of the
                                            held-out test data the kept training data covers
                                            (relations, types, entities)
  test_categories_in.txt, test_categories_out.txt   the test categories of each side, e.g.
                                            for CATEGORIES=... of the pipeline jobs

The test files are not filtered: evaluate.py --domains / --exclude_domains scores each side.

    python training/domain_split.py --hold_out webnlg2020 --out build/domain_split/webnlg2020
    python training/domain_split.py --hold_out Film:MusicalWork:Scientist --out ...
    python training/domain_split.py --train_domains Airport:City:Food --out ...

Presets: webnlg2020 = the unseen categories of WebNLG+ 2020 (Film, MusicalWork, Scientist;
Castro Ferreira et al., 2020); webnlg2017 = those of WebNLG 2017 (Artist, Athlete,
CelestialBody, MeanOfTransportation, Politician; Gardent et al., 2017).
The training job scripts call this with HOLD_OUT=... or TRAIN_DOMAINS=... .
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESETS = {"webnlg2020": ["Film", "MusicalWork", "Scientist"],
           "webnlg2017": ["Artist", "Athlete", "CelestialBody", "MeanOfTransportation", "Politician"]}
SAMPLE = {"train": 3000, "dev": 500}             # as the release: --max_per_entity 3 --seed 13


def domain_of(index):
    """'1_Airport_train_11', '1_Airport_doc1', '1_Airport' -> 'Airport' (the category without
    its size prefix; the same rule as evaluate.py --domains)."""
    m = re.match(r"\d+_([^_]+)", str(index))
    return m.group(1) if m else str(index)


def parse_domains(spec):
    """'webnlg2020', 'Film:MusicalWork:Scientist', 'Film MusicalWork', 'Film,Scientist' -> list."""
    if not spec:
        return []
    if spec.strip() in PRESETS:
        return list(PRESETS[spec.strip()])
    return [d for d in re.split(r"[:,\s]+", spec.strip()) if d]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def coverage(data_dir, held, kept):
    """For each held-out domain: how much of its test data the kept domains' training data covers."""
    def load(split):
        rel, typ, ent, n = defaultdict(Counter), defaultdict(set), defaultdict(set), Counter()
        path = data_dir / f"{split}.jsonl"
        if not path.is_file():
            return None
        for r in read_jsonl(path):
            d = domain_of(r["index"])
            n[d] += 1
            for t in r.get("triplets") or []:
                rel[d][t.get("relation")] += 1
                typ[d].update(x for x in (t.get("subject_type"), t.get("object_type")) if x)
            ent[d].update(e["URI"] for e in r.get("entities") or [] if e.get("URI"))
        return rel, typ, ent, n
    train, test = load("train"), load("test")
    if not train or not test:
        return None
    krel = set().union(*(set(train[0][d]) for d in kept))
    ktyp = set().union(*(train[1][d] for d in kept))
    kent = set().union(*(train[2][d] for d in kept))
    out, tot, seen = {}, 0, 0
    for d in held:
        rels = test[0][d]
        t, s = sum(rels.values()), sum(c for r, c in rels.items() if r in krel)
        tot, seen = tot + t, seen + s
        out[d] = {"test_texts": test[3][d], "test_triples": t,
                  "relations_seen": round(s / t, 3) if t else None,
                  "types_seen": round(len(test[1][d] & ktyp) / len(test[1][d]), 3) if test[1][d] else None,
                  "entities_seen": round(len(test[2][d] & kent) / len(test[2][d]), 3) if test[2][d] else None}
    out["all_held_out"] = {"test_triples": tot, "relations_seen": round(seen / tot, 3) if tot else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    side = ap.add_mutually_exclusive_group(required=True)
    side.add_argument("--hold_out", help=f"domains to leave out: a preset ({', '.join(PRESETS)}) or a list")
    side.add_argument("--train_domains", help="train only on these domains (the rest is held out)")
    ap.add_argument("--release", type=Path, default=ROOT / "data/go-kgc", help="the dataset (default: %(default)s)")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    a = ap.parse_args(argv)

    P = a.release / "prompts"
    for f in (P / "extraction/train.jsonl", P / "linking/train.jsonl", a.release / "documents/test/categories.txt"):
        if not f.is_file():
            ap.error(f"{f} not found (--release: the unpacked dataset)")
    test_cats = (a.release / "documents/test/categories.txt").read_text(encoding="utf-8").split()
    all_domains = sorted({domain_of(c) for c in test_cats})
    named = parse_domains(a.hold_out or a.train_domains)
    unknown = [d for d in named if d not in all_domains]
    if unknown or not named:
        ap.error(f"unknown domain(s) {unknown or named}; the domains are: {' '.join(all_domains)}")
    held = named if a.hold_out else [d for d in all_domains if d not in named]
    kept = [d for d in all_domains if d not in held]
    if not kept or not held:
        ap.error("this leaves no domain to train on, or none held out")

    out, counts = a.out, {}
    for task, files in (("extraction", ("train", "dev")), ("linking", ("train", "dev"))):
        for s in files:
            rows = read_jsonl(P / task / f"{s}.jsonl")
            keep = [r for r in rows if domain_of(r["index"]) in kept]
            write_jsonl(out / task / f"{s}.jsonl", keep)
            counts[f"{task}/{s}.jsonl"] = {"release": len(rows), "kept": len(keep)}
    for s, target in SAMPLE.items():                 # re-sample linking from the kept mentions
        cmd = [sys.executable, str(ROOT / "dataset_construction/6_linking/sample_linking_train.py"),
               "--linking", str(out / f"linking/{s}.jsonl"),
               "--candidates", str(a.release / f"candidates/candidates_{s}.jsonl"),
               "--descriptions", str(a.release / "kb/entities.json"),
               "--output", str(out / f"linking/{s}_sampled.jsonl"),
               "--target", str(target), "--max_per_entity", "3", "--seed", "13"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"sample_linking_train.py failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
        counts[f"linking/{s}_sampled.jsonl"] = {"release": len(read_jsonl(P / f"linking/{s}_sampled.jsonl")),
                                                "kept": len(read_jsonl(out / f"linking/{s}_sampled.jsonl"))}
    cats_in = [c for c in test_cats if domain_of(c) in kept]
    cats_out = [c for c in test_cats if domain_of(c) in held]
    (out / "test_categories_in.txt").write_text("\n".join(cats_in) + "\n", encoding="utf-8")
    (out / "test_categories_out.txt").write_text("\n".join(cats_out) + "\n", encoding="utf-8")
    preset = next((k for k, v in PRESETS.items() if sorted(v) == sorted(held)), None)
    split = {"preset": preset, "held_out": held, "kept": kept, "files": counts,
             "test_categories": {"in": len(cats_in), "out": len(cats_out)},
             "held_out_coverage_by_kept_training": coverage(a.release / "data", held, kept)}
    (out / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")

    print(f"held out ({len(held)}): {' '.join(held)}" + (f"  [{preset}]" if preset else ""))
    for k, v in counts.items():
        print(f"  {k:34} {v['kept']:>6} of {v['release']}")
    cov = split["held_out_coverage_by_kept_training"]
    if cov:
        print(f"  held-out test triples whose relation is in the kept training data: "
              f"{cov['all_held_out']['relations_seen']:.0%} of {cov['all_held_out']['test_triples']}")
    print(f"-> {out}/  (split.json, test_categories_in.txt / _out.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
