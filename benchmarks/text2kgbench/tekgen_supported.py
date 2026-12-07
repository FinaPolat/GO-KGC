#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
Score TekGen systems again on the test sentences whose gold triples the sentence can support:
a diagnostic next to the official scores, not a replacement.

    python benchmarks/text2kgbench/tekgen_supported.py --t2k ../Text2KGBench \
        --system "GO-KGC 8B"=tekgen/Qwen3-8B-GO-KGC --baselines --out tekgen/supported

A test sentence is kept when every one of its gold triples passes both checks below, which
look only at the gold and the sentence, never at a system's output, so every system is scored
on the same sentences. Sentences without gold triples are dropped too (they score 0 for every
system). The kept sentences, with their gold and each system's answers, are scored by
Text2KGBench's own run_eval.py, unchanged.

  entity not in the sentence   the gold subject or object cannot be found in the sentence:
                               not as a substring (lowercased, letters and digits only), not by
                               a word of four or more letters ("Kushiro River" for "The
                               Kushiro", "Fatso the Cat" for "his cat Fatso"), and not as the
                               initials of its words ("PGP" for "Pretty Good Privacy"). Drops
                               gold entities the sentence does not name ("Platinum Grit" for
                               "The series was created by ..."), and also Wikidata labels the
                               sentence words differently ("athletics competitor" for "track
                               and field athlete").
  date not in the sentence     the gold object is a Wikidata date ("20 July 2001", "01 January
                               2010" for a year, "00 June 1962" for a month) whose day and month
                               the sentence does not give: the year alone is not enough, since
                               Wikidata's day and month cannot be read from it.
  --exclude FILE               gold triples to drop besides these, e.g. those judged by hand
                               not to be stated in the sentence: one per line,
                               <sentence id><TAB><subject><TAB><relation><TAB><object>, or a
                               sentence id alone to drop the whole sentence.

Writes to --out: report.md (how many sentences and triples each check drops, per ontology, and
the scores), ground_truth/ and selected/ (the kept sentences), and per system its filtered
answers and run_eval.py's scores.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tekgen_report import KEYS, load  # noqa: E402

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
STOP = {"the", "and", "for", "from", "with", "of", "in", "on", "at", "a", "an"}
DATE = re.compile(r"(\d{1,2})\s+([A-Za-z]*)\s*(\d{3,4})")


def key(s):
    return re.sub(r"[\W_]+", "", str(s).lower())


def words(s):
    return re.findall(r"[0-9a-z]+", str(s).lower())


def found(entity, sentence):
    """The entity occurs in the sentence: as a substring, by a word of 4+ letters, or as the
    initials of its words."""
    if key(entity) and key(entity) in key(sentence):
        return True
    sw = set(words(sentence))
    if any(len(w) >= 4 and w not in STOP and w in sw for w in words(entity)):
        return True
    caps = [w for w in re.findall(r"[A-Za-z0-9]+", str(entity)) if w.lower() not in STOP]
    initials = "".join(w[0] for w in caps).lower()
    return len(initials) >= 2 and initials in sw


def date_unsupported(obj, sentence):
    """The gold object is a Wikidata date whose day and month the sentence does not give."""
    m = DATE.fullmatch(str(obj).strip())
    if not m:
        return False
    day, month, year = int(m[1]), m[2].lower(), m[3]
    if day == 0 or not month or month not in MONTHS:
        return True                                   # month or year precision: no day to find
    s = str(sentence).lower()
    mo = MONTHS.index(month) + 1
    pats = [rf"\b0?{day}(st|nd|rd|th)?\s+{month[:3]}\w*,?\s+{year}\b",
            rf"\b{month[:3]}\w*\.?\s+0?{day}(st|nd|rd|th)?,?\s+{year}\b",
            rf"\b{year}-0?{mo}-0?{day}\b", rf"\b0?{day}[./]0?{mo}[./]{year}\b"]
    return not any(re.search(p, s) for p in pats)


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def write_jsonl(rows, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t2k", required=True, help="the cloned Text2KGBench repository")
    ap.add_argument("--system", action="append", default=[], metavar="NAME=DIR",
                    help="a system's folder from tekgen_to_t2k.py (it has llm_responses/); repeat")
    ap.add_argument("--baselines", action="store_true", help="also score Text2KGBench's Vicuna-13B and Alpaca-LoRA-13B")
    ap.add_argument("--exclude", help="gold triples or sentences to drop as well (see above)")
    ap.add_argument("--out", default="tekgen/supported", help="output folder (default tekgen/supported)")
    a = ap.parse_args()

    t2k = Path(a.t2k).resolve()
    src = t2k / "data" / "wikidata_tekgen"
    out = Path(a.out).resolve()
    if not (src / "ground_truth").is_dir():
        sys.exit(f"{src}/ground_truth not found; --t2k is the Text2KGBench repository")
    systems = []
    if a.baselines:
        systems += [("Vicuna-13B (Text2KGBench)", src / "baselines" / "Vicuna-13B" / "llm_responses"),
                    ("Alpaca-LoRA-13B (Text2KGBench)", src / "baselines" / "Alpaca-LoRA-13B" / "llm_responses")]
    for s in a.system:
        name, _, path = s.partition("=")
        systems.append((name, Path(path).resolve() / "llm_responses"))
    if not systems:
        sys.exit("give --system NAME=DIR and/or --baselines")

    excl_triples, excl_ids = set(), set()
    if a.exclude:
        for line in open(a.exclude, encoding="utf-8"):
            parts = [x.strip() for x in line.rstrip("\n").split("\t")]
            if len(parts) == 4:
                excl_triples.add((parts[0], key(parts[1]), key(parts[2]), key(parts[3])))
            elif parts and parts[0]:
                excl_ids.add(parts[0])

    sent = {}
    for f in src.glob("test/ont_*_test.jsonl"):
        sent.update({r["id"]: r["sent"] for r in read_jsonl(f)})
    stats = defaultdict(Counter)
    kept = {}
    ontos = []
    for gf in sorted(src.glob("ground_truth/ont_*_ground_truth.jsonl"), key=lambda p: int(p.name.split("_")[1])):
        onto = gf.name[len("ont_"):-len("_ground_truth.jsonl")]
        ontos.append(onto)
        rows = []
        for r in read_jsonl(gf):
            st = stats[onto]
            st["sentences"] += 1
            s = sent.get(r["id"], "")
            trs = r.get("triples", [])
            st["gold triples"] += len(trs)
            if not trs:
                st["dropped: no gold triples"] += 1
                continue
            if r["id"] in excl_ids:
                st["dropped: excluded by hand"] += 1
                continue
            bad = Counter()
            for t in trs:
                if not (found(t["sub"], s) and found(t["obj"], s)):
                    bad["entity not in the sentence"] += 1
                elif date_unsupported(t["obj"], s):
                    bad["date not in the sentence"] += 1
                elif (r["id"], key(t["sub"]), key(t["rel"]), key(t["obj"])) in excl_triples:
                    bad["excluded by hand"] += 1
            for k, v in bad.items():
                st[f"gold triples: {k}"] += v
            if bad:
                st["dropped: " + bad.most_common(1)[0][0]] += 1
                continue
            st["kept sentences"] += 1
            st["kept gold triples"] += len(trs)
            rows.append(r)
        kept[onto] = {r["id"] for r in rows}
        write_jsonl(rows, out / "ground_truth" / f"ont_{onto}_ground_truth.jsonl")
        sel = src / "manually_verified_sentences" / f"selected_ont_{onto}.txt"
        if sel.exists():
            ids = [x.strip() for x in open(sel, encoding="utf-8") if x.strip() in kept[onto]]
            (out / "selected").mkdir(parents=True, exist_ok=True)
            (out / "selected" / f"selected_ont_{onto}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    scores = []
    for name, resp_dir in systems:
        slug = re.sub(r"[^\w.-]+", "_", name).strip("_")
        sd = out / "systems" / slug
        for onto in ontos:
            files = sorted(resp_dir.glob(f"ont_{onto}_*.jsonl"))
            if not files:
                sys.exit(f"{name}: no answers for ont_{onto} in {resp_dir}")
            rows = [r for r in read_jsonl(files[0]) if r["id"] in kept[onto]]
            write_jsonl(rows, sd / "llm_responses" / f"ont_{onto}_llm_responses.jsonl")
        (sd / "eval_metrics").mkdir(parents=True, exist_ok=True)
        for f in (sd / "eval_metrics").glob("*.jsonl"):
            f.unlink()
        config = {"onto_list": ontos,
                  "path_patterns": {"sys": f"{sd}/llm_responses/ont_$$onto$$_llm_responses.jsonl",
                                    "gt": f"{out}/ground_truth/ont_$$onto$$_ground_truth.jsonl",
                                    "onto": f"{src}/ontologies/$$onto$$_ontology.json",
                                    "output": f"{sd}/eval_metrics/ont_$$onto$$_llm_stats.jsonl",
                                    "selected_ids": f"{out}/selected/selected_ont_$$onto$$.txt"},
                  "avg_out_file": f"{sd}/eval_metrics/ont_llm_avg_stats.jsonl"}
        (sd / "eval_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        with open(sd / "run_eval.log", "w", encoding="utf-8") as log:
            p = subprocess.run([sys.executable, "run_eval.py", "--eval_config_path", str(sd / "eval_config.json")],
                               cwd=t2k / "src" / "evaluation", stdout=log, stderr=subprocess.STDOUT)
        if p.returncode:
            sys.exit(f"run_eval.py failed for {name}; see {sd / 'run_eval.log'}")
        scores.append((name, load(sd / "eval_metrics" / "ont_llm_avg_stats.jsonl")))
        print(f"scored {name}")

    tot = Counter()
    for st in stats.values():
        tot.update(st)
    L = ["# TekGen, the sentences whose gold triples the sentence supports", "",
         "A diagnostic next to the official scores: Text2KGBench's run_eval.py on the test sentences "
         "whose every gold triple passes the checks of tekgen_supported.py (the gold subject and "
         "object are found in the sentence; a gold date's day and month are given in it). The "
         "checks look only at the gold and the sentences, so all systems are scored on the same "
         "sentences.", "",
         f"Kept: **{tot['kept sentences']} of {tot['sentences']} test sentences**, "
         f"{tot['kept gold triples']} of {tot['gold triples']} gold triples.", "",
         "| Sentences | Count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(tot.items()) if k.startswith(("dropped", "kept sentences"))]
    L += ["", "| Gold triples | Count |", "|---|---|"]
    L += [f"| {k[len('gold triples: '):]} | {v} |" for k, v in sorted(tot.items()) if k.startswith("gold triples: ")]
    L += ["", "| Ontology | Sentences | Kept |", "|---|---|---|"]
    L += [f"| {o} | {stats[o]['sentences']} | {stats[o]['kept sentences']} |" for o in ontos]

    def table(k, title):
        T = [f"### {title}", "", "| System | " + " | ".join(h for _, h in KEYS) + " |", "|---|" + "---|" * len(KEYS)]
        for name, sc in scores:
            v = sc.get(k)
            T.append(f"| {name} | " + " | ".join("--" if not v or kk not in v else f"{100 * v[kk]:.0f}"
                                                for kk, _ in KEYS) + " |")
        return T + [""]
    L += ["", "## Scores", "", "Scores in %; SH, RH, OH: lower is better.", ""]
    L += table(("global", "global"), "Kept test sentences")
    L += table(("global", "selected"), "Kept sentences that are also manually verified")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[L.index("## Scores"):]))
    print(f"-> {out / 'report.md'}")


if __name__ == "__main__":
    main()
