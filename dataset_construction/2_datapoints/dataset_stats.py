"""
Statistics of the aligned OSKGC ontologies and the checked datapoints, per category and
overall, as a Markdown report for the paper and its reviewers.

    python dataset_stats.py --classes build/alignment/classes --relations build/alignment/relations \
        --datapoints datapoints_checked/dev datapoints_checked/train datapoints_checked/test --out STATS.md

The category name is <size>_<domain> (e.g. 2_Airport): OSKGC splits each domain by the number
of triples per text, and each size has its own ontology. The report therefore groups by
category, by domain and by size.

Ontologies (per category file, and all files combined):
  classes (DBpedia / local), relations (entity-valued / text-valued, DBpedia / local),
  subClassOf edges, hierarchy depth, relations with an "any of" domain or range,
  and how many categories share each term.
Datapoints (per category, domain, size and split, and overall):
  texts, triples, triples per text, words per text, relations used vs. available,
  literal objects, entity links with a DBpedia URI / null, the most frequent relations
  and types, and train/test overlap (texts, triples, entities): the questions a reviewer
  asks about leakage and difficulty.
Also writes STATS_ontologies.csv and STATS_categories.csv next to --out.

Requires: pip install rdflib
"""

import argparse
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import BNode, Graph, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

DBO = "http://dbpedia.org/ontology/"
SPLITS = ["dev", "train", "test"]


def size_domain(cat):
    m = re.match(r"^(\d+)_(.+)$", cat)
    return (int(m.group(1)), m.group(2)) if m else (0, cat)


def fmt(x, nd=1):
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return out


# ---------------------------------------------------------------- ontologies

def top(counter, n):
    """The n most frequent items; equal counts in name order, so the report is the same on every run."""
    return sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[:n]


def category_of(path):
    """1_Airport_classes.ttl (align_ontology.py) or 1_Airport.ttl (the earlier layout) -> 1_Airport"""
    return path.stem[:-len("_classes")] if path.stem.endswith("_classes") else path.stem


def onto_stats(path, cons_dir):
    """A category's classes file read together with its relations file (<category>_relations.ttl,
    or <category>_constraints.ttl in the earlier layout)."""
    g = Graph()
    g.parse(path)
    if cons_dir:
        for name in (f"{category_of(path)}_relations.ttl", f"{category_of(path)}_constraints.ttl"):
            c = Path(cons_dir) / name
            if c.exists():
                g.parse(c)
                break
    classes = {c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
    obj = set(g.subjects(RDF.type, OWL.ObjectProperty))
    dat = set(g.subjects(RDF.type, OWL.DatatypeProperty))
    rels = obj | dat
    parents = defaultdict(set)
    for s, o in g.subject_objects(RDFS.subClassOf):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            parents[s].add(o)

    def depth(c, seen=()):
        ps = [p for p in parents.get(c, ()) if p not in seen]
        return 1 + max((depth(p, seen + (c,)) for p in ps), default=0)

    union = sum(1 for p in rels for ax in (RDFS.domain, RDFS.range) for v in g.objects(p, ax)
                if isinstance(v, BNode) and g.value(v, OWL.unionOf) is not None)
    return {
        "classes": classes, "relations": rels,
        "n_classes": len(classes), "dbo_classes": sum(str(c).startswith(DBO) for c in classes),
        "n_rel": len(rels), "obj": len(obj - dat), "dat": len(dat - obj), "both": len(obj & dat),
        "dbo_rel": sum(str(p).startswith(DBO) for p in rels),
        "edges": sum(len(v) for k, v in parents.items() if k in classes),
        "depth": max((depth(c) for c in classes), default=0),
        "union": union,
    }


# ---------------------------------------------------------------- datapoints

def read_datapoints(folders):
    for d in map(Path, folders):
        for f in sorted(d.rglob("*.jsonl")):
            split = d.name if d.name in SPLITS else next((p for p in f.parts if p in SPLITS), d.name)
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield split, json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", "--ontologies", dest="ontologies", required=True,
                    help="alignment/classes (<category>_classes.ttl; the earlier alignment/updated_ontologies works too)")
    ap.add_argument("--relations", "--constraints", dest="constraints", default=None,
                    help="alignment/relations (<category>_relations.ttl; the earlier alignment/constraints works too)")
    ap.add_argument("--datapoints", nargs="+", required=True, help="datapoints_checked/dev .../train .../test")
    ap.add_argument("--out", default="STATS.md")
    ap.add_argument("--top", type=int, default=15, help="rows in the most-frequent lists")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = ["# OSKGC benchmark: ontology and dataset statistics", "",
          "Categories are `<size>_<domain>`: OSKGC splits each domain by the number of triples per text "
          "(size 1, 2, 3), and each size has its own ontology. Terms are counted once per ontology file; "
          "\"combined\" counts distinct IRIs over all files.", ""]

    # ---------------- ontologies
    onto = {}
    for f in sorted(Path(args.ontologies).glob("*.ttl"), key=lambda p: size_domain(category_of(p))[::-1]):
        if f.stem == "hierarchy":
            continue
        onto[category_of(f)] = onto_stats(f, args.constraints)
    print(f"{len(onto)} category ontologies", flush=True)

    rows = []
    for cat, s in onto.items():
        rows.append([cat, s["n_classes"], s["dbo_classes"], s["n_classes"] - s["dbo_classes"], s["n_rel"],
                     s["obj"], s["dat"] + s["both"], s["dbo_rel"], s["n_rel"] - s["dbo_rel"], s["edges"],
                     s["depth"], s["union"]])
    hdr = ["category", "classes", "DBpedia", "local", "relations", "entity-valued", "text-valued",
           "DBpedia", "local", "subClassOf edges", "max depth", "any-of domains/ranges"]
    with open(out.with_name(out.stem + "_ontologies.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)

    all_cls = Counter(c for s in onto.values() for c in s["classes"])
    all_rel = Counter(p for s in onto.values() for p in s["relations"])
    n = len(onto)
    vals = lambda k: [s[k] for s in onto.values()]
    md += ["## 1. Ontologies", "",
           f"{n} category ontologies ({len({size_domain(c)[1] for c in onto})} domains × "
           f"{len({size_domain(c)[0] for c in onto})} sizes).", ""]
    md += [f"*What this shows:* the size of the {n} category ontologies (`updated_ontologies/<category>.ttl`, "
           "read together with its constraints file so domains and ranges are included). Each row is one measure; "
           "min, median, mean and max are taken over the ontology files. Classes are IRIs typed `owl:Class`; "
           "relations are IRIs typed `owl:ObjectProperty` or `owl:DatatypeProperty`. subClassOf edges are "
           "`rdfs:subClassOf` statements whose child is a class of that ontology. Hierarchy depth is the number of "
           "classes on the longest chain from a class up to a root (a class without a parent has depth 1). "
           "\"Combined\" is the number of distinct IRIs over all files.", ""]
    md += table(["", "min", "median", "mean", "max", "combined (distinct)"], [
        ["classes per ontology", min(vals("n_classes")), statistics.median(vals("n_classes")),
         statistics.mean(vals("n_classes")), max(vals("n_classes")), len(all_cls)],
        ["relations per ontology", min(vals("n_rel")), statistics.median(vals("n_rel")),
         statistics.mean(vals("n_rel")), max(vals("n_rel")), len(all_rel)],
        ["subClassOf edges", min(vals("edges")), statistics.median(vals("edges")),
         statistics.mean(vals("edges")), max(vals("edges")), "-"],
        ["hierarchy depth", min(vals("depth")), statistics.median(vals("depth")),
         statistics.mean(vals("depth")), max(vals("depth")), "-"],
    ])
    dbo_c = sum(str(c).startswith(DBO) for c in all_cls)
    dbo_r = sum(str(p).startswith(DBO) for p in all_rel)
    md += ["", "**Combined over all ontologies**", "",
           "*What this shows:* all ontologies merged. \"Distinct\" is the number of different IRIs in the union; "
           "\"DBpedia IRIs\" are those in the `dbo:` namespace (share of distinct in brackets), \"local IRIs\" the "
           "rest (`cls:` and `rel:`, one namespace per category). The last three columns count each IRI by the number "
           "of ontology files that declare it: only one, 2 to 9, or 10 or more.", ""]
    md += table(["", "distinct", "DBpedia IRIs", "local IRIs", "in 1 ontology", "in 2-9", "in 10+"], [
        ["classes", len(all_cls), f"{dbo_c} ({pct(dbo_c, len(all_cls))})", len(all_cls) - dbo_c,
         sum(v == 1 for v in all_cls.values()), sum(2 <= v <= 9 for v in all_cls.values()),
         sum(v >= 10 for v in all_cls.values())],
        ["relations", len(all_rel), f"{dbo_r} ({pct(dbo_r, len(all_rel))})", len(all_rel) - dbo_r,
         sum(v == 1 for v in all_rel.values()), sum(2 <= v <= 9 for v in all_rel.values()),
         sum(v >= 10 for v in all_rel.values())],
    ])
    md += ["", "Local IRIs are per category (each has its own namespace), so a local term used in several "
               "categories counts once per category here; DBpedia IRIs are shared.", "",
           "**Most widely shared terms** (number of ontologies)", "",
           f"*What this shows:* the 10 classes and the 10 relations declared in the most ontology files, side by side "
           f"as two independent lists; the number is how many of the {n} files declare that IRI.", ""]
    name = lambda t: str(t).replace(DBO, "dbo:").rsplit("#", 1)[-1]
    shared = [[name(c), k] for c, k in top(all_cls, 10)]
    shared_r = [[name(p), k] for p, k in top(all_rel, 10)]
    md += table(["class", "ontologies", "relation", "ontologies"],
                [a + b for a, b in zip(shared, shared_r)])
    md += ["", "**Per category ontology** (also in `" + out.stem + "_ontologies.csv`)", "",
           "*What this shows:* one row per ontology file. Classes are split into `dbo:` (DBpedia) and local IRIs. "
           "Relations are split by kind: entity-valued = declared only as `owl:ObjectProperty`; text-valued = "
           "declared as `owl:DatatypeProperty` (including the few declared as both kinds, such as season), and by "
           "namespace (DBpedia or local). subClassOf edges and max depth as above. \"Any-of domains/ranges\" counts "
           "domain and range statements that are an `owl:unionOf` class, so one relation can count twice.", ""]
    md += table(hdr, rows)

    # ---------------- datapoints
    per = defaultdict(lambda: defaultdict(Counter))      # cat -> split -> counters
    words = defaultdict(list)                             # split -> words per text
    tpt = defaultdict(Counter)                            # split -> triples per text histogram
    rel_used = defaultdict(set)                           # cat -> relations used
    rel_freq, type_freq = Counter(), Counter()
    texts, trip, ents = defaultdict(set), defaultdict(set), defaultdict(set)
    for split, r in read_datapoints(args.datapoints):
        cat = r["category"]
        c = per[cat][split]
        c["texts"] += 1
        c["triples"] += len(r["triples"])
        c["literal"] += sum(t["object_type"].startswith("xsd:") for t in r["triples"])
        c["links"] += len(r.get("entity_links", []))
        c["null"] += sum(e["URI"] is None for e in r.get("entity_links", []))
        c["rel_available"] = len(r.get("relations", []))
        c["classes_available"] = len(r.get("classes", []))
        words[split].append(len(r["input_text"].split()))
        tpt[split][len(r["triples"])] += 1
        texts[split].add(r["input_text"].strip().lower())
        for t in r["triples"]:
            rel_used[cat].add(t["relation"])
            rel_freq[t["relation"]] += 1
            type_freq[t["subject_type"]] += 1
            type_freq[t["object_type"]] += 1
            trip[split].add((t["subject"], t["relation"], t["object"]))
        for e in r.get("entity_links", []):
            if e["URI"]:
                ents[split].add(e["URI"])
    splits = [s for s in SPLITS if any(s in v for v in per.values())]
    print(f"{sum(c['texts'] for v in per.values() for c in v.values())} texts in {len(per)} categories", flush=True)

    tot = {s: Counter() for s in splits}
    for v in per.values():
        for s in splits:
            tot[s].update({k: x for k, x in v[s].items() if not k.endswith("available")})
    all_t = Counter()
    for s in splits:
        all_t.update(tot[s])
    md += ["", "## 2. Dataset", ""]
    srows = []
    for s in splits + ["all"]:
        c = all_t if s == "all" else tot[s]
        w_ = [x for sp in (splits if s == "all" else [s]) for x in words[sp]]
        srows.append([s, c["texts"], c["triples"], c["triples"] / max(c["texts"], 1),
                      statistics.mean(w_) if w_ else 0, f"{c['literal']} ({pct(c['literal'], c['triples'])})",
                      c["links"], f"{c['links'] - c['null']} ({pct(c['links'] - c['null'], c['links'])})", c["null"]])
    md += ["*What this shows:* the checked datapoints (`datapoints_checked/<split>/*.jsonl`), one row per split "
           "and one for all. Texts = JSON lines (one per data entry); triples = gold triples; triples per text = "
           "triples / texts; words per text = mean number of whitespace-separated tokens in `input_text`. Literal "
           "objects = triples whose `object_type` is an `xsd:` datatype (share of triples). Entity links = entries "
           "in `entity_links`, i.e. the distinct entities of each text (subjects and non-literal objects; an entity "
           "in two texts counts twice). \"With DBpedia URI\" = links with a URI (share of links); \"null\" = links "
           "whose gold entity has no DBpedia page, where an entity linker should abstain.", ""]
    md += table(["split", "texts", "triples", "triples per text", "words per text", "literal objects",
                 "entity links", "with DBpedia URI", "null (abstain)"], srows)
    md += ["", "**Triples per text**", "",
           "*What this shows:* how many texts have exactly k gold triples (one column per k), per split.", ""]
    ks = sorted({k for s in splits for k in tpt[s]})
    md += table(["split"] + [str(k) for k in ks],
                [[s] + [tpt[s][k] for k in ks] for s in splits])

    # per size and per domain
    for label, key in (("size (triples per text in OSKGC)", lambda c: size_domain(c)[0]),
                       ("domain", lambda c: size_domain(c)[1])):
        agg = defaultdict(lambda: defaultdict(Counter))
        for cat, v in per.items():
            for s in splits:
                agg[key(cat)][s].update({k: x for k, x in v[s].items() if not k.endswith("available")})
        md += ["", f"**Per {label}**", "",
               ("*What this shows:* texts and triples summed over all categories of the same "
                + ("size (the number before the underscore in the category name)" if label.startswith("size")
                   else "domain (the name after the underscore)")
                + ", per split and in total; triples per text = all triples / all texts."), ""]
        rws = []
        for k in sorted(agg):
            a = agg[k]
            t_all = sum(a[s]["triples"] for s in splits)
            x_all = sum(a[s]["texts"] for s in splits)
            rws.append([k] + [a[s]["texts"] for s in splits] + [x_all, t_all, t_all / max(x_all, 1)])
        md += table([label.split(" ")[0]] + [f"{s} texts" for s in splits] + ["texts", "triples", "triples per text"], rws)

    # per category
    crows = []
    for cat in sorted(per, key=lambda c: size_domain(c)[::-1]):
        v = per[cat]
        x = sum(v[s]["texts"] for s in splits)
        t = sum(v[s]["triples"] for s in splits)
        avail = max(v[s]["rel_available"] for s in splits)
        links = sum(v[s]["links"] for s in splits)
        null = sum(v[s]["null"] for s in splits)
        crows.append([cat] + [v[s]["texts"] for s in splits] + [t, max(v[s]["classes_available"] for s in splits),
                                                               avail, len(rel_used[cat]), pct(len(rel_used[cat]), avail),
                                                               links, null])
    chdr = ["category"] + [f"{s} texts" for s in splits] + ["triples", "classes in prompt", "relations in prompt",
                                                          "relations used", "schema used", "entity links", "null links"]
    with open(out.with_name(out.stem + "_categories.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(chdr)
        w.writerows(crows)
    md += ["", "**Per category** (also in `" + out.stem + "_categories.csv`)", "",
           "*What this shows:* one row per category. Texts per split; triples over all splits. \"Classes in prompt\" "
           "and \"relations in prompt\" are the lengths of the `classes` and `relations` fields of its datapoints, "
           "i.e. the full category ontology the model is given. \"Relations used\" = distinct relation names in "
           "the category's gold triples over all splits; \"schema used\" = relations used / relations in prompt, "
           "so the rest of the schema acts as distractors. Entity links and null links are summed over splits.", ""]
    md += table(chdr, crows)

    # frequencies
    md += ["", f"**Most frequent relations** ({len(rel_freq)} distinct relation names in gold triples)", "",
           "*What this shows:* the number of gold triples per relation name over all splits and categories, and "
           "its share of all triples. Counted by name, not IRI: a local relation with the same name in several "
           "categories counts as one.", ""]
    md += table(["relation", "triples", "share"], [[k, v, pct(v, sum(rel_freq.values()))] for k, v in top(rel_freq, args.top)])
    long_tail = sum(1 for v in rel_freq.values() if v < 10)
    md += ["", f"{long_tail} relation names occur in fewer than 10 triples.", "",
           f"**Most frequent types** (subject and object types; {len(type_freq)} distinct)", "",
           "*What this shows:* how often each class name occurs as `subject_type` or `object_type` in gold triples. "
           "Each triple counts twice, once for its subject and once for its object; a literal object counts its "
           "datatype (e.g. `xsd:string`).", ""]
    md += table(["type", "occurrences"], [[k, v] for k, v in top(type_freq, args.top)])

    # overlap
    if "train" in splits:
        md += ["", "## 3. Overlap between splits", "",
               "*What this shows:* how much of dev and test also occurs anywhere in train. Each cell gives the "
               "distinct items of that split found in train, of all its distinct items. Texts: `input_text`, "
               "lower-cased and stripped, as an exact string match. Triples: the same (subject, relation, object). "
               "Entities: the same DBpedia URI in `entity_links` (null links excluded). Entity overlap is expected, "
               "since WebNLG-derived data reuses entities across texts; text overlap means duplicate texts.", ""]
        orow = []
        for s in [x for x in splits if x != "train"]:
            orow.append([s, f"{len(texts[s] & texts['train'])} of {len(texts[s])} ({pct(len(texts[s] & texts['train']), len(texts[s]))})",
                         f"{len(trip[s] & trip['train'])} of {len(trip[s])} ({pct(len(trip[s] & trip['train']), len(trip[s]))})",
                         f"{len(ents[s] & ents['train'])} of {len(ents[s])} ({pct(len(ents[s] & ents['train']), len(ents[s]))})"])
        md += table(["split", "texts also in train", "distinct triples also in train", "distinct entities also in train"], orow)

    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out}, {out.stem}_ontologies.csv and {out.stem}_categories.csv")


if __name__ == "__main__":
    main()