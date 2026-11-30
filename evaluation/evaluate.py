"""
evaluate.py -- the full GO-KGC evaluation and error analysis in one script.

It replaces evaluation_script.py, calculate_triplet_scores.py, oskgc_evaluation.py,
evaluate_grounding.py, evaluate_all.py, error_analysis.py and evaluate_linking.py, and
gives the same numbers (see "Differences" below for the few deliberate exceptions).

WHAT IT MEASURES
  Extraction (with --predictions, or --run_dir for pipeline output):
    [1] Triples: AEVS Partial / Strict / Exact P/R/F1 (WebNLG normalization and alignment).
    [2] OSKGC: exact triple P/R/F1, typing P/R/F1 ((entity, type) pairs, pooled and per
        role), Structural Similarity SS_head / SS_tail / SS, macro over entries; per-type
        tables in scores.json.
    [3] Grounding: anchor detection P/R/F1, anchor-type accuracy, share of predicted
        anchors found in the input text, unmatched anchors cut differently vs. not in text.
    [4] Schema conformance: relation, types, domain and range of each predicted triplet.
    [5] Recall by relation_cue and output health (missing, unparseable, empty, truncated).
    Each is also broken down by domain and by gold triple count.
  Error analysis (same inputs):
    [E1] every gold triple is correct / wrong (which element, how) / reversed / missed;
         every spurious prediction is a duplicate / out-of-schema relation / not in text /
         extra; [E2] type errors (too general, too specific, sibling, ...); [E3] schema
         violations; [E4] anchor errors; [E5] per-relation P/R/F1 and confusions;
         [E6] counts by domain. Examples per category in report.txt; every error in
         errors.jsonl / errors.csv.
  Linking (with --linking_predictions, or --run_dir when the run has
    linking_predictions.jsonl):
    accuracy, P/R/F1, linker-only recall/F1, "None of the candidates" P/R/F1, confusion
    matrix, error types, same-name confusions, candidate position bias, by entity type
    and for coreferent mentions. For pipeline runs also end-to-end linking: correct links
    over all gold entity mentions, including the ones extraction missed.

INPUTS
  Model predictions on the OSKGC texts (the inference client's output):
    python evaluation/evaluate.py \\
        --predictions predictions/GO-KGC-sft-epoch1/dev_messages_predictions.jsonl \\
        --source      build/full/dev_full.jsonl \\
        --output_dir  results/GO-KGC-sft-epoch1/dev

  Add the linking predictions of the same model (both parts in one report):
        --linking_predictions predictions/GO-KGC-sft-epoch1/dev_linking_messages_predictions.jsonl \\
        --linking_gold        data/go-kgc/prompts/linking/dev.jsonl

  Linking only: leave out --predictions.

  Pipeline output (pipeline.py / run_gokgc.sh): point --run_dir at one category folder or
  at the folder that holds all category folders, and --source at the documents file that
  prepare_data.py wrote for the same split:
    python evaluation/evaluate.py \\
        --run_dir    kg_out/test \\
        --source     data/go-kgc/documents/test/documents_source.jsonl \\
        --output_dir results/pipeline/test

  Prediction rows: index, category, prediction (the model's JSON answer), target,
  finish_reason. --source rows: index, category, input_text, anchors, triplets, classes
  (or entity_types), relations, hierarchy. Without --source the gold comes from each
  row's "target", and the checks that need the text or the schema are reported as n/a.

OUTPUTS in --output_dir
  report.txt          all scores, the error analysis with examples, the linking report
  scores.json         everything: {"extraction", "error_analysis", "linking", "settings"}
  per_row.jsonl       row-level metrics
  errors.jsonl/.csv   one row per error: index, domain, text, level, category, gold, prediction
  linking_details.jsonl   one row per linked mention (with linking)
  collected_predictions.jsonl   (--run_dir) the pipeline triplets as prediction rows

SCORING RULES (unchanged from the original scripts)
  - A missing prediction row or an unparseable / cut-off prediction is an empty extraction
    (every gold triple missed); it is never dropped.
  - Predictions without anchors score 0 on anchors; without types, 0 on typing and SS.
  - If the gold has no anchors, hierarchy or schema, those metrics are n/a, not 0.
  - SS uses --hierarchy_xml (default: OSKGC's hierarchy.xml next to this script, as in
    oskgc_evaluation.py); 'per_record' uses each record's own hierarchy instead.

DIFFERENCES FROM THE ORIGINAL SCRIPTS
  - With --normalize_dates the dates are normalized once, before everything, so the
    relation-cue recall and the error analysis use the same converted dates as the
    triple scores (evaluate_all.py normalized only for the triple scores).
  - evaluation_script.py's legacy XML mode and its sklearn "Full triplet scores" are not
    included (evaluate_all.py did not use them either).
  - Each entry's triples are aligned once and reused for all groups (faster; same result).

Requirements: nltk (with punkt_tab), unidecode; python-dateutil for --normalize_dates.
"""

import argparse
import csv
import difflib
import functools
import json
import math
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

try:
    from unidecode import unidecode
except ImportError:
    sys.exit("evaluate.py needs unidecode: pip install unidecode")
try:
    import nltk
except ImportError:
    sys.exit("evaluate.py needs nltk: pip install nltk (and nltk.download('punkt_tab'))")
try:
    from dateutil import parser as dateparser
except ImportError:  # only needed with --normalize_dates
    dateparser = None

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HIERARCHY = os.path.join(HERE, "hierarchy.xml") if os.path.exists(os.path.join(HERE, "hierarchy.xml")) else None


# =============================================================================
# 1. Reading and parsing
# =============================================================================

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def maybe_json(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return x
    return x


def as_list(x):
    if x is None:
        return []
    return [x] if isinstance(x, str) else list(x)


def try_parse_json_blob(raw):
    """Best-effort parse of a possibly messy JSON answer: code fences, text around the
    outermost braces and trailing commas are tolerated."""
    if raw is None:
        return None
    text = raw.strip() if isinstance(raw, str) else raw
    if not isinstance(text, str):
        return text
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    attempts = [text]
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last != -1 and last > first:
        attempts.append(text[first:last + 1])
    for candidate in attempts:
        try:
            return json.loads(candidate)
        except Exception:
            pass
        try:
            return json.loads(re.sub(r",\s*([\]}])", r"\1", candidate))
        except Exception:
            pass
    return None


def parse_model_json(value):
    """A prediction/target field (dict or JSON string) -> dict, or None if unparseable."""
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    return try_parse_json_blob(value)


def triplet_dicts(obj):
    """Triplets with string subject, relation and object."""
    if not isinstance(obj, dict) or not isinstance(obj.get("triplets"), list):
        return []
    return [t for t in obj["triplets"]
            if isinstance(t, dict) and all(isinstance(t.get(k), str) for k in ("subject", "relation", "object"))]


def anchor_dicts(obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("anchors"), list):
        return []
    return [a for a in obj["anchors"] if isinstance(a, dict) and isinstance(a.get("anchor_text"), str)]


_CATEGORY_RE = re.compile(r"^(\d+)_(.+)$")


DOMAIN_PRESETS = {"webnlg2020": ["Film", "MusicalWork", "Scientist"],     # WebNLG+ 2020 unseen categories
                  "webnlg2017": ["Artist", "Athlete", "CelestialBody", "MeanOfTransportation", "Politician"]}
_DOMAIN_RE = re.compile(r"^\d+_([^_]+)")


def domain_of_index(index):
    """'1_Airport_doc1', '1_Airport_test_11', '1_Airport' -> 'Airport' (None if not of that form)."""
    m = _DOMAIN_RE.match(str(index or ""))
    return m.group(1) if m else None


def parse_domains(spec):
    """'webnlg2020' | 'Film:MusicalWork:Scientist' | 'Film,Scientist' | 'Film Scientist' -> set."""
    if not spec:
        return None
    spec = spec.strip()
    return set(DOMAIN_PRESETS.get(spec) or [d for d in re.split(r"[:,\s]+", spec) if d])


def domain_filter(keep, drop):
    """A predicate on an index (or category): its domain is in `keep` and not in `drop`."""
    if not keep and not drop:
        return None
    return lambda index: (domain_of_index(index) in keep if keep else True) and \
        (domain_of_index(index) not in drop if drop else True)


def parse_category(category, fallback_n):
    """'1_Airport' -> ('Airport', 1)."""
    m = _CATEGORY_RE.match(category) if isinstance(category, str) else None
    if m:
        return m.group(2), int(m.group(1))
    return (category if category else "unknown"), fallback_n


# =============================================================================
# 2. WebNLG normalization, token scores and alignment (evaluation_script.py)
# =============================================================================

def normalize_triple(raw):
    """camelCase split, '_' -> ' ', lowercase, collapse spaces, unidecode, and a trailing
    '(...)' removed from the object."""
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw).lower()
    t = re.sub(r"_", " ", t).lower()
    t = re.sub(r"\s+", " ", t).lower()
    t = unidecode(t)
    parts = t.split(" | ")
    m = re.search(r"^(.*?)(\s\((.*?)\))$", parts[-1])
    if m:
        parts[-1] = m.group(1)
        t = " | ".join(parts)
    return t


@functools.lru_cache(maxsize=None)
def tok(text):
    """nltk.word_tokenize, or a regex if punkt is not installed (as safe_word_tokenize)."""
    try:
        return tuple(nltk.word_tokenize(text))
    except Exception:
        return tuple(re.findall(r"\w+|[^\w\s]", text, re.UNICODE))


def tokenizer_in_use():
    try:
        nltk.word_tokenize("test")
        return "nltk.word_tokenize (punkt)"
    except Exception:
        return "regex fallback (punkt not installed)"


def element_score(ref, cand):
    s = {"tp": 0, "fp": 0, "fn": 0}
    for c in cand:
        if c in ref:
            s["tp"] += 1
        else:
            s["fp"] += 1
    for r in ref:
        if r not in cand:
            s["fn"] += 1
    return s


def triple_score(ref_triple, cand_triple):
    r, c = ref_triple.split(" | "), cand_triple.split(" | ")
    return (element_score(tok(r[0]), tok(c[0])), element_score(tok(r[1]), tok(c[1])),
            element_score(tok(r[2]), tok(c[2])))


def combine_scores(subj, pred, obj):
    tp = subj["tp"] + pred["tp"] + obj["tp"]
    fp = subj["fp"] + pred["fp"] + obj["fp"]
    fn = subj["fn"] + pred["fn"] + obj["fn"]
    p = tp / (tp + fp) if tp + fp > 0 else 0
    r = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0
    return {"totalf1": f1, "totalprecision": p, "totalrecall": r,
            "subject": subj, "predicate": pred, "object": obj}


def aligned_triples(ref, cand, scores):
    """Greedy one-to-one alignment, highest total F1 first (getAlignedTriples)."""
    aligned = {}
    if not ref or not cand:
        return aligned
    order = sorted(range(len(scores)), key=lambda k: scores[k]["totalf1"], reverse=True)
    ref_used, cand_used = set(), set()
    for i in order:
        j, k = scores[i]["ref"], scores[i]["cand"]
        if j not in ref_used and k not in cand_used:
            ref_used.add(j)
            cand_used.add(k)
            aligned[j] = k
    return aligned


def align_entry(ref, cand):
    """Score every (gold, predicted) pair of one entry and align them."""
    scores, pairs = [], {}
    for j, rt in enumerate(ref):
        for k, ct in enumerate(cand):
            s = combine_scores(*triple_score(rt, ct))
            s["ref"], s["cand"] = j, k
            scores.append(s)
            pairs[(j, k)] = s
    return pairs, aligned_triples(ref, cand, scores)


# =============================================================================
# 3. Dates (--normalize_dates)
# =============================================================================

_MONTHS = (r"january|february|march|april|may|june|july|august|september|october|november|december|"
           r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_DATE_LIKE = re.compile(rf"(?=.*\d)(?:.*\b(?:{_MONTHS})\.?(?![a-z]))|^\d{{4}}\s*-\s*\d{{1,2}}(\s*-\s*\d{{1,2}})?$", re.I)


def canon_date(value):
    """'October 9, 1983' / '9 october 1983' / '1983-10-09' -> '1983-10-09'; other values unchanged."""
    from datetime import datetime
    v = value.strip().strip('"').strip()
    if not _DATE_LIKE.search(v) or dateparser is None:
        return value
    try:
        d = dateparser.parse(re.sub(r"\s*-\s*", "-", v), default=datetime(1, 1, 1))
    except (ValueError, OverflowError):
        return value
    return d.date().isoformat()


def normalize_dates(entries):
    out, changed = [], 0
    for entry in entries:
        new = []
        for t in entry:
            parts = t.split(" | ")
            if len(parts) == 3:
                obj = canon_date(parts[2])
                if obj != parts[2]:
                    parts[2] = obj
                    changed += 1
                t = " | ".join(parts)
            new.append(t)
        out.append(new)
    return out, changed


# =============================================================================
# 4. Partial / Strict / Exact (calculate_triplet_scores.py)
# =============================================================================

def add_counts(acc, s):
    acc["tp"] += s["tp"]
    acc["fp"] += s["fp"]
    acc["fn"] += s["fn"]


def prf_dict(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r > 0 else 0.0}


def n_tokens(triple):
    parts = triple.split(" | ")
    return len(tok(parts[0])) + len(tok(parts[1])) + len(tok(parts[2]))


def compute_pse(entries, idx):
    """Partial / Strict counts and Exact stats over the entries `idx`; uses each entry's
    precomputed alignment."""
    partial, strict = {"tp": 0, "fp": 0, "fn": 0}, {"tp": 0, "fp": 0, "fn": 0}
    correct = possible = actual = 0
    for i in idx:
        e = entries[i]
        ref, cand, pairs, al = e["ref"], e["cand"], e["pairs"], e["alignment"]
        possible += len(ref)
        actual += len(cand)
        for j, k in al.items():
            s = pairs[(j, k)]
            for x in (s["subject"], s["predicate"], s["object"]):
                add_counts(strict, x)
            if s["totalf1"] >= 0.99:
                correct += 1
            rp, cp = ref[j].split(" | "), cand[k].split(" | ")
            add_counts(partial, element_score(tok(rp[0]) + tok(rp[1]) + tok(rp[2]),
                                              tok(cp[0]) + tok(cp[1]) + tok(cp[2])))
        used_cands = set(al.values())
        for j, t in enumerate(ref):
            if j not in al:
                n = n_tokens(t)
                strict["fn"] += n
                partial["fn"] += n
        for k, t in enumerate(cand):
            if k not in used_cands:
                n = n_tokens(t)
                strict["fp"] += n
                partial["fp"] += n
    p = correct / actual if actual > 0 else 0.0
    r = correct / possible if possible > 0 else 0.0
    exact = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r > 0 else 0.0,
             "correct": correct, "possible": possible, "actual": actual}
    return partial, strict, exact


# =============================================================================
# 5. OSKGC typing and Structural Similarity (oskgc_evaluation.py)
# =============================================================================

def parse_hierarchy_file(xml_path):
    root = ET.parse(xml_path).getroot()
    hierarchy, child_counts, sibling_counts = {}, {}, {}

    def build(node, path):
        name = node.get("name")
        if not name:
            return
        hierarchy[name] = path + [name]
        children = node.findall("entity_type")
        child_counts[name] = len(children)
        for c in children:
            if c.get("name"):
                sibling_counts[c.get("name")] = len(children) - 1
        for c in children:
            build(c, path + [name])

    for child in root.findall("entity_type"):
        build(child, [])
    return hierarchy, child_counts, sibling_counts


def distance_to_root(hierarchy, t):
    return len(hierarchy[t]) - 1 if t in hierarchy else None


def distance_between_types(hierarchy, t1, t2):
    if t1 in hierarchy and t2 in hierarchy:
        p1, p2 = hierarchy[t1], hierarchy[t2]
        lca = None
        for a, b in zip(p1, p2):
            if a == b:
                lca = a
            else:
                break
        if lca:
            return (len(p1) - p1.index(lca) - 1) + (len(p2) - p2.index(lca) - 1), lca
    return None, None


def calculate_ss_score(hierarchy, child_counts, sibling_counts, true_type, pred_type):
    """OSKGC Algorithm 1: ancestor match / LCA match with a sibling-entropy penalty."""
    if true_type == pred_type:
        return distance_to_root(hierarchy, true_type), 0, 1
    if true_type not in hierarchy or pred_type not in hierarchy:
        return None, None, 0
    D = distance_to_root(hierarchy, true_type)
    if D == 0:
        return "root", "root", 1 if true_type == pred_type else 0
    true_path = hierarchy[true_type]
    if pred_type in true_path:
        d = len(true_path) - true_path.index(pred_type) - 1
        return D, d, math.exp(-2 * d / D)
    _, lca = distance_between_types(hierarchy, true_type, pred_type)
    if not lca:
        return D, None, 0
    d = len(hierarchy[true_type]) - hierarchy[true_type].index(lca) - 1
    d_prime = len(hierarchy[pred_type]) - hierarchy[pred_type].index(lca) - 1
    entropy = math.log2(sibling_counts.get(pred_type, 0) + 1)
    return D, d, math.exp(-2 * d / D) * math.exp(-1.5 * d_prime / (D + entropy))


def dedup_triples(triples):
    seen, out = set(), []
    for t in triples:
        key = tuple(t[k].lower().strip() for k in ("subject", "subjectType", "predicate", "object", "objectType"))
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def triple_f1(pred, gold):
    """Exact (subject, predicate, object) match, rounded as in oskgc_evaluation.py."""
    key = lambda t: (t["subject"].lower().strip(), t["predicate"].lower().strip(), t["object"].lower().strip())
    ps, gs = {key(t) for t in pred}, {key(t) for t in gold}
    tp = len(ps & gs)
    if tp == 0:
        return 0.0, 0.0, 0.0
    p, r = tp / len(ps), tp / len(gs)
    return round(p, 3), round(r, 3), round(2 * p * r / (p + r), 3)


def to_type_pair(text, typ):
    return text.lower().strip(), typ.lower().strip()


def pair_prf(pred_pairs, gold_pairs):
    if not pred_pairs and not gold_pairs:
        return 0.0, 0.0, 0.0
    tp = len(pred_pairs & gold_pairs)
    p = tp / len(pred_pairs) if pred_pairs else 0.0
    r = tp / len(gold_pairs) if gold_pairs else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return round(p, 3), round(r, 3), round(f1, 3)


def to_oskgc(triples, require_types):
    """Triplet dicts -> oskgc_evaluation's shape; missing types become ""."""
    out = []
    for t in triples:
        s, r, o = t.get("subject", ""), t.get("relation", ""), t.get("object", "")
        st, ot = t.get("subject_type"), t.get("object_type")
        st = st if isinstance(st, str) else ""
        ot = ot if isinstance(ot, str) else ""
        if not (s and r and o):
            continue
        if require_types and not (st and ot):
            continue
        out.append({"subject": s, "subjectType": st, "predicate": r, "object": o, "objectType": ot})
    return dedup_triples(out)


def typed_pairs(triples, role=None):
    """(entity, type) pairs; a slot without a type contributes nothing."""
    pairs = set()
    for t in triples:
        if role in (None, "subject") and t["subjectType"]:
            pairs.add(to_type_pair(t["subject"], t["subjectType"]))
        if role in (None, "object") and t["objectType"]:
            pairs.add(to_type_pair(t["object"], t["objectType"]))
    return pairs


OSKGC_KEYS = ["triplet_p", "triplet_r", "triplet_f1", "type_p", "type_r", "type_f1",
              "subj_f1", "obj_f1", "ss_h", "ss_t", "ss"]


def ss_triple(hier, pt, gt):
    """SS of one predicted vs. gold triple; an empty type scores 0."""
    hierarchy, child_counts, sibling_counts = hier

    def slot(true_t, pred_t):
        if not true_t or not pred_t:
            return 0.0
        return calculate_ss_score(hierarchy, child_counts, sibling_counts, true_t, pred_t)[2]
    h, t = slot(gt["subjectType"], pt["subjectType"]), slot(gt["objectType"], pt["objectType"])
    return h, t, h * t


def oskgc_row(pred, gold, hier):
    """One entry's OSKGC metrics -> (metrics, per-type contributions)."""
    if not pred:
        return {k: 0.0 for k in OSKGC_KEYS}, None
    p, r, f1 = triple_f1(pred, gold)
    pred_pairs, gold_pairs = typed_pairs(pred), typed_pairs(gold)
    type_p, type_r, type_f1 = pair_prf(pred_pairs, gold_pairs)
    _, _, subj_f1 = pair_prf(typed_pairs(pred, "subject"), typed_pairs(gold, "subject"))
    _, _, obj_f1 = pair_prf(typed_pairs(pred, "object"), typed_pairs(gold, "object"))
    sh, st_, s_all = [], [], []
    for pt in pred:
        best = next((gt for gt in gold if gt["predicate"] == pt["predicate"]), None)
        h, t, c = ss_triple(hier, pt, best) if best else (0.0, 0.0, 0.0)
        sh.append(h)
        st_.append(t)
        s_all.append(c)
    n_lab, n_pred = len(gold), len(pred)
    penalty = 1.0 if n_lab >= n_pred else (n_lab / n_pred) ** 2
    metrics = {"triplet_p": p, "triplet_r": r, "triplet_f1": f1,
               "type_p": type_p, "type_r": type_r, "type_f1": type_f1,
               "subj_f1": subj_f1, "obj_f1": obj_f1,
               "ss_h": sum(sh) * penalty / n_lab, "ss_t": sum(st_) * penalty / n_lab,
               "ss": sum(s_all) * penalty / n_lab}
    per_type = {"tp": defaultdict(int), "fp": defaultdict(int), "fn": defaultdict(int),
                "ss": defaultdict(list), "display": {}}
    for t in gold + pred:
        per_type["display"].setdefault(t["subjectType"].lower().strip(), t["subjectType"])
        per_type["display"].setdefault(t["objectType"].lower().strip(), t["objectType"])
    for key in pred_pairs:
        (per_type["tp"] if key in gold_pairs else per_type["fp"])[key[1]] += 1
    for key in gold_pairs:
        if key not in pred_pairs:
            per_type["fn"][key[1]] += 1
    for gt in gold:
        mp = next((pt for pt in pred if pt["predicate"] == gt["predicate"]), None)
        h, t = ss_triple(hier, mp, gt)[:2] if mp else (0.0, 0.0)
        per_type["ss"][gt["subjectType"].lower().strip()].append(h)
        per_type["ss"][gt["objectType"].lower().strip()].append(t)
    return metrics, per_type


# =============================================================================
# 6. Anchors and grounding (evaluate_grounding.py)
# =============================================================================

def normalize_heavy(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text)).replace("_", " ")
    return re.sub(r"\s+", " ", unidecode(text).lower()).strip()


def normalize_light(text):
    return unidecode(str(text)).lower()


def tokenize_simple(text):
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def char_sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_score(g, p):
    """AEVS anchor match: identical, or token Jaccard >= 0.6 and char similarity >= 0.8."""
    if g["norm"] == p["norm"]:
        return 1.0
    j, c = jaccard(g["tokens"], p["tokens"]), char_sim(g["norm"], p["norm"])
    return (j + c) / 2 if j >= 0.6 and c >= 0.8 else 0.0


def raw_pair_score(g, p):
    """match_score without the threshold, to find the closest gold anchor for examples."""
    if g["norm"] == p["norm"]:
        return 1.0
    return (jaccard(g["tokens"], p["tokens"]) + char_sim(g["norm"], p["norm"])) / 2


def anchor_kind(t):
    t = str(t).strip().lower() if t else ""
    if t in ("entity", "relation"):
        return t
    return "literal" if t in ("attribute", "literal") else "other"


def build_anchor(a):
    norm = normalize_heavy(a.get("anchor_text", ""))
    return {"text": a.get("anchor_text", ""), "norm": norm, "tokens": tokenize_simple(norm),
            "type": anchor_kind(a.get("anchor_type"))}


def greedy_align_anchors(gold, pred):
    scored = []
    for gi in range(len(gold)):
        for pi in range(len(pred)):
            s = match_score(gold[gi], pred[pi])
            if s > 0:
                scored.append((s, gi, pi))
    scored.sort(reverse=True, key=lambda x: x[0])
    mg, mp, pairs = set(), set(), []
    for s, gi, pi in scored:
        if gi in mg or pi in mp:
            continue
        mg.add(gi)
        mp.add(pi)
        pairs.append((gi, pi, s))
    return pairs, mg, mp


def check_grounding(anchor_text, text_light):
    """Is the anchor in the input text: exact substring, or a token window with >= 80% overlap."""
    needle = normalize_light(anchor_text).strip()
    if not needle:
        return False, "empty"
    if needle in text_light:
        return True, "exact"
    nt, ht = tokenize_simple(needle), tokenize_simple(text_light)
    if not nt or not ht:
        return False, "not_found"
    win, best = len(nt), 0.0
    for start in range(0, max(1, len(ht) - win + 1)):
        best = max(best, sum(1 for a, b in zip(nt, ht[start:start + win]) if a == b) / win)
    return (True, "fuzzy") if best >= 0.8 else (False, "not_found")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)


def grounding_row(pred_raw, gold_raw, input_text):
    gold = [build_anchor(a) for a in gold_raw]
    pred = [build_anchor(a) for a in pred_raw]
    pairs, mg, mp = greedy_align_anchors(gold, pred)
    row = {"det_tp": len(pairs), "det_fp": len(pred) - len(mp), "det_fn": len(gold) - len(mg),
           "gold_by_type": defaultdict(int), "found_by_type": defaultdict(int),
           "confusion": defaultdict(lambda: defaultdict(int)),
           "pred_total": len(pred), "pred_grounded": 0, "unmatched_boundary": 0, "unmatched_hallucinated": 0,
           "grounding_checked": input_text is not None}
    for gi, g in enumerate(gold):
        row["gold_by_type"][g["type"]] += 1
        if gi in mg:
            row["found_by_type"][g["type"]] += 1
    for gi, pi, _ in pairs:
        row["confusion"][gold[gi]["type"]][pred[pi]["type"]] += 1
    if input_text is not None:
        light = normalize_light(input_text)
        for pi, p in enumerate(pred):
            ok = check_grounding(p["text"], light)[0]
            row["pred_grounded"] += int(ok)
            if pi not in mp:
                row["unmatched_boundary" if ok else "unmatched_hallucinated"] += 1
    return row, (gold, pred, pairs, mg, mp)


# =============================================================================
# 7. Schema (evaluate_all.py)
# =============================================================================

def is_literal_type(t):
    return isinstance(t, str) and (t.startswith("xsd:") or t.startswith("rdf:"))


class Schema:
    """One record's schema: classes, relations with domain/range, hierarchy."""

    def __init__(self, record):
        classes = maybe_json(record.get("classes", record.get("entity_types")))
        relations = maybe_json(record.get("relations"))
        hierarchy = maybe_json(record.get("hierarchy"))
        self.has_relations = relations is not None
        self.has_classes = classes is not None
        self.has_hierarchy = bool(hierarchy)
        self.classes = set(as_list(classes))
        self.relation_names, self.domain, self.range = set(), {}, {}
        for r in as_list(relations):
            if isinstance(r, dict):
                name = r.get("name") or r.get("label") or r.get("id")
                self.relation_names.add(name)
                self.domain[name] = as_list(r.get("domain"))
                self.range[name] = as_list(r.get("range"))
            else:
                self.relation_names.add(r)
        self.valid_types = set(self.classes)   # literal types are valid object types too
        for name in self.relation_names:
            self.valid_types.update(t for t in self.domain.get(name, []) + self.range.get(name, [])
                                    if is_literal_type(t))
        self.parent, self.multi_parent = {}, set()
        for h in as_list(hierarchy):
            if isinstance(h, (list, tuple)) and len(h) >= 2:
                child, par = h[0], h[1]
            elif isinstance(h, dict):
                child, par = h.get("domain"), h.get("range")
            else:
                continue
            if not child or not par:
                continue
            if child in self.parent and self.parent[child] != par:
                self.multi_parent.add(child)
                continue
            self.parent[child] = par

    def ancestors_and_self(self, t):
        out, seen = [], set()
        while t and t not in seen:
            out.append(t)
            seen.add(t)
            t = self.parent.get(t)
        return out

    def fits(self, t, allowed):
        """t equals one of `allowed` or is a subtype of one."""
        if not allowed:
            return True
        if not isinstance(t, str) or not t:
            return False
        return any(a in allowed for a in self.ancestors_and_self(t))

    def oskgc_hierarchy(self):
        types = set(self.classes) | set(self.parent) | set(self.parent.values())
        children = defaultdict(list)
        for c, p in self.parent.items():
            children[p].append(c)
        hierarchy = {t: list(reversed(self.ancestors_and_self(t))) for t in types}
        child_counts = {t: len(children.get(t, [])) for t in types}
        sibling_counts = {k: len(kids) - 1 for kids in children.values() for k in kids}
        return hierarchy, child_counts, sibling_counts


_schema_cache = {}


def get_schema(record):
    key = json.dumps([record.get("classes", record.get("entity_types")), record.get("relations"),
                      record.get("hierarchy")], sort_keys=True, default=str)
    if key not in _schema_cache:
        _schema_cache[key] = Schema(record)
    return _schema_cache[key]


SCHEMA_KEYS = ["n", "relation_ok", "subject_type_ok", "object_type_ok", "domain_ok", "range_ok", "conformant"]


def schema_row(pred_triples, schema):
    if schema is None or not schema.has_relations:
        return None
    c = {k: 0 for k in SCHEMA_KEYS}
    c["out_of_schema_relations"], c["out_of_schema_types"] = defaultdict(int), defaultdict(int)
    for t in pred_triples:
        c["n"] += 1
        rel, st, ot = t.get("relation"), t.get("subject_type"), t.get("object_type")
        rel_ok = rel in schema.relation_names
        st_ok = isinstance(st, str) and st in schema.valid_types
        ot_ok = isinstance(ot, str) and ot in schema.valid_types
        dom_ok = rel_ok and schema.fits(st, schema.domain.get(rel, []))
        rng_ok = rel_ok and schema.fits(ot, schema.range.get(rel, []))
        c["relation_ok"] += rel_ok
        c["subject_type_ok"] += st_ok
        c["object_type_ok"] += ot_ok
        c["domain_ok"] += dom_ok
        c["range_ok"] += rng_ok
        c["conformant"] += rel_ok and st_ok and ot_ok and dom_ok and rng_ok
        if not rel_ok:
            c["out_of_schema_relations"][str(rel)] += 1
        for x, ok in ((st, st_ok), (ot, ot_ok)):
            if not ok:
                c["out_of_schema_types"][str(x) if x else "<missing>"] += 1
    return c


def cue_row(gold_tr, e):
    """Exact-match recall per relation_cue, on the entry's alignment."""
    out = defaultdict(lambda: {"gold": 0, "exact": 0, "aligned": 0})
    if not e["ref"]:
        return out
    for j in range(len(e["ref"])):
        cue = (gold_tr[j].get("relation_cue") if j < len(gold_tr) else None) or "unknown"
        out[cue]["gold"] += 1
        if j in e["alignment"]:
            out[cue]["aligned"] += 1
            if e["pairs"][(j, e["alignment"][j])]["totalf1"] >= 0.99:
                out[cue]["exact"] += 1
    return out


# =============================================================================
# 8. Aggregation (evaluate_all.py)
# =============================================================================

def ratio(a, b):
    return a / b if b else 0.0


def prf_counts(tp, fp, fn):
    p, r, f1 = prf(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def aggregate(idx, rows, entries, flags):
    idx = list(idx)
    out = {"n_entries": len(idx)}
    pc, sc, ex = compute_pse(entries, idx)
    out["triples"] = {"partial": prf_dict(pc), "strict": prf_dict(sc), "exact": ex}

    def macro(key):
        rr = [rows[i][key] for i in idx if rows[i][key] is not None]
        if not rr:
            return None
        return {"n_entries": len(rr), **{k: sum(r[k] for r in rr) / len(rr) for k in OSKGC_KEYS}}
    out["oskgc"] = macro("oskgc")
    out["oskgc_original_rows_only"] = macro("oskgc_orig")
    if out["oskgc"] and not flags["gold_has_types"]:
        for k in OSKGC_KEYS[3:]:
            out["oskgc"][k] = None

    if flags["gold_has_anchors"] or flags["pred_has_anchors"]:
        g = [rows[i]["grounding"] for i in idx]
        tp, fp, fn = (sum(x[k] for x in g) for k in ("det_tp", "det_fp", "det_fn"))
        typ_total = sum(sum(sum(v.values()) for v in x["confusion"].values()) for x in g)
        typ_ok = sum(sum(x["confusion"][t][t] for t in list(x["confusion"])) for x in g)
        recall_by_type = {}
        for t in ("entity", "relation", "literal"):
            tot = sum(x["gold_by_type"][t] for x in g)
            if tot:
                fnd = sum(x["found_by_type"][t] for x in g)
                recall_by_type[t] = {"found": fnd, "total": tot, "recall": ratio(fnd, tot)}
        has_gold = flags["gold_has_anchors"]
        grounding = {"anchor_detection": prf_counts(tp, fp, fn) if has_gold else None,
                     "anchor_recall_by_gold_type": recall_by_type if has_gold else None,
                     "anchor_type_accuracy_given_detected": ratio(typ_ok, typ_total) if has_gold else None}
        if flags["has_input_text"]:
            pred_total = sum(x["pred_total"] for x in g)
            grounded = sum(x["pred_grounded"] for x in g)
            bm = sum(x["unmatched_boundary"] for x in g)
            hal = sum(x["unmatched_hallucinated"] for x in g)
            grounding.update({"predicted_anchors": pred_total,
                              "grounding_rate": ratio(grounded, pred_total),
                              "ungrounded_rate": ratio(pred_total - grounded, pred_total) if pred_total else 0.0,
                              "unmatched_boundary_mismatch": bm, "unmatched_hallucinated": hal,
                              "hallucinated_share_of_unmatched": ratio(hal, bm + hal)})
        else:
            grounding["grounding_rate"] = None
        out["grounding"] = grounding
    else:
        out["grounding"] = None

    srows = [rows[i]["schema"] for i in idx if rows[i]["schema"] is not None]
    if srows:
        tot = {k: sum(s[k] for s in srows) for k in SCHEMA_KEYS}
        out["schema"] = {"predicted_triplets": tot["n"],
                         **{f"{k}_rate": ratio(tot[k], tot["n"]) for k in SCHEMA_KEYS if k != "n"}}
    else:
        out["schema"] = None

    cue = defaultdict(lambda: {"gold": 0, "exact": 0, "aligned": 0})
    for i in idx:
        for c, v in rows[i]["cue"].items():
            for k in v:
                cue[c][k] += v[k]
    out["recall_by_relation_cue"] = {
        c: {"gold_triplets": v["gold"], "exact_recall": ratio(v["exact"], v["gold"]),
            "aligned_share": ratio(v["aligned"], v["gold"])}
        for c, v in sorted(cue.items())} if flags["gold_has_cue"] else None
    out["health"] = {k: sum(rows[i]["health"][k] for i in idx)
                     for k in ("missing_prediction", "unparseable", "empty", "truncated", "no_gold_triplets")}
    return out


# =============================================================================
# 9. Error analysis (error_analysis.py)
# =============================================================================

ELEMENTS = ("subject", "relation", "object")
GOLD_SIDE = ["correct", "wrong", "reversed", "missed"]


def base_norm(text):
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text)).replace("_", " ")
    return re.sub(r"\s+", " ", unidecode(t).lower()).strip()


def squash(text):
    return re.sub(r"[^0-9a-z]", "", base_norm(text))


def word_set(text):
    return set(re.findall(r"\w+", base_norm(text)))


def same_date(a, b):
    if dateparser is None:
        return False
    da, db = canon_date(a), canon_date(b)
    return da != a and da == db


def value_difference(gold, pred):
    """format_only / boundary / partial / different."""
    if squash(gold) == squash(pred) or same_date(gold, pred):
        return "format_only"
    g, p = base_norm(gold), base_norm(pred)
    if g and p and (g in p or p in g):
        return "boundary"
    if word_set(gold) & word_set(pred):
        return "partial"
    return "different"


def fmt_triple(t, with_types=True):
    if t is None:
        return ""
    if with_types:
        return (f"{t.get('subject')} [{t.get('subject_type') or '-'}] | {t.get('relation')} | "
                f"{t.get('object')} [{t.get('object_type') or '-'}]")
    return f"{t.get('subject')} | {t.get('relation')} | {t.get('object')}"


def type_relation(gold_t, pred_t, paths, schema):
    if not pred_t:
        return "missing"
    if pred_t == gold_t:
        return "exact"
    if is_literal_type(gold_t) or is_literal_type(pred_t):
        return "literal"
    if schema is not None and schema.has_classes and pred_t not in schema.valid_types:
        return "out_of_schema"
    gp, pp = paths.get(gold_t), paths.get(pred_t)
    if gp and pp:
        if pred_t in gp:
            return "too_general"
        if gold_t in pp:
            return "too_specific"
        if gp[0] == pp[0]:
            return "sibling"
    return "unrelated"


class Collector:
    def __init__(self):
        self.errors = []
        self.counts = defaultdict(Counter)
        self.by_domain = defaultdict(lambda: defaultdict(Counter))
        self.rel_gold, self.rel_pred = Counter(), Counter()
        self.rel_tp_gold, self.rel_tp_pred = Counter(), Counter()
        self.rel_confusion = Counter()
        self.type_confusion = Counter()
        self.type_confusion_by_domain = defaultdict(Counter)

    def count(self, section, key, domain, n=1):
        self.counts[section][key] += n
        self.by_domain[domain][section][key] += n

    def error(self, row, level, category, subcategory="", gold=None, pred=None, detail=None):
        self.errors.append({"index": row["index"], "domain": row["domain"], "n_triples": row["n_triples"],
                            "input_text": row["input_text"], "level": level, "category": category,
                            "subcategory": subcategory, "gold": gold, "prediction": pred, "detail": detail or {}})


def analyse_row(row, gold_tr, pred_tr, e, anchors, schema, paths, C):
    domain, text = row["domain"], row["input_text"]
    light = normalize_light(text) if text is not None else None
    ref, cand, by_pair, alignment = e["ref"], e["cand"], e["pairs"], e["alignment"]

    for t in gold_tr:
        C.rel_gold[t["relation"]] += 1
    for t in pred_tr:
        C.rel_pred[t["relation"]] += 1

    # E1 triples
    for j, k in alignment.items():
        g, p = gold_tr[j], pred_tr[k]
        rn, cn = ref[j].split(" | "), cand[k].split(" | ")
        if by_pair[(j, k)]["totalf1"] >= 0.99:
            C.count("triples", "correct", domain)
            C.rel_tp_gold[g["relation"]] += 1
            C.rel_tp_pred[p["relation"]] += 1
        elif len(rn) == 3 and len(cn) == 3 and cn[0] == rn[2] and cn[2] == rn[0] and cn[0] != cn[2]:
            C.count("triples", "reversed", domain)
            C.error(row, "triple", "reversed", "", fmt_triple(g), fmt_triple(p))
        else:
            wrong = [x for i, x in enumerate(ELEMENTS) if len(rn) != 3 or len(cn) != 3 or rn[i] != cn[i]]
            cat = "wrong_" + "+".join(wrong) if wrong else "wrong_tokens"
            detail = {}
            for x in ("subject", "object"):
                if x in wrong:
                    d = value_difference(g[x], p[x])
                    detail[x] = d
                    C.count(f"{x}_value_difference", d, domain)
            if "relation" in wrong:
                detail["relation"] = f"{g['relation']} -> {p['relation']}"
                C.rel_confusion[(g["relation"], p["relation"])] += 1
            C.count("triples", "wrong", domain)
            C.count("wrong_elements", cat, domain)
            sub = ", ".join(f"{x}: {detail[x]}" for x in ("subject", "object") if x in detail)
            C.error(row, "triple", cat, sub, fmt_triple(g), fmt_triple(p), detail)

        # E2 types, where that side's value matches
        for x, ix in (("subject", 0), ("object", 2)):
            if len(rn) != 3 or len(cn) != 3 or rn[ix] != cn[ix]:
                continue
            gt, pt = g.get(f"{x}_type"), p.get(f"{x}_type")
            if not gt:
                continue
            rel = type_relation(gt, pt, paths, schema)
            C.count("types", rel, domain)
            C.count(f"types_{x}", rel, domain)
            if rel != "exact":
                C.type_confusion[(gt, pt or "<missing>")] += 1
                C.type_confusion_by_domain[domain][(gt, pt or "<missing>")] += 1
                C.error(row, "type", rel, x, f"{g[x]} [{gt}]", f"{p[x]} [{pt or '-'}]",
                        {"role": x, "gold_type": gt, "predicted_type": pt})

    seen, used = set(), set(alignment.values())
    for k, p in enumerate(pred_tr):
        if k in used:
            seen.add(cand[k])
            continue
        if cand[k] in seen:
            sub = "duplicate"
        elif schema is not None and schema.has_relations and p["relation"] not in schema.relation_names:
            sub = "out_of_schema_relation"
        elif light is not None and not all(check_grounding(p[x], light)[0] for x in ("subject", "object")):
            sub = "not_in_text"
        else:
            sub = "extra"
        seen.add(cand[k])
        C.count("spurious", sub, domain)
        C.count("pred_side", "spurious", domain)
        C.error(row, "triple", "spurious", sub, None, fmt_triple(p))
    C.count("pred_side", "paired", domain, len(alignment))

    for j, g in enumerate(gold_tr):
        cue = g.get("relation_cue") or "unknown"
        if j in alignment:
            C.count("paired_by_cue", cue, domain)
        else:
            C.count("triples", "missed", domain)
            C.count("missed_by_cue", cue, domain)
            C.error(row, "triple", "missed", cue, fmt_triple(g), None, {"relation_cue": cue})

    # E3 schema
    if schema is not None and schema.has_relations:
        for p in pred_tr:
            rel, st, ot = p.get("relation"), p.get("subject_type"), p.get("object_type")
            problems = []
            if rel not in schema.relation_names:
                problems.append(("relation_not_in_schema", {"relation": rel}))
            for role, t in (("subject", st), ("object", ot)):
                if not (isinstance(t, str) and t in schema.valid_types):
                    problems.append((f"{role}_type_invalid", {"type": t or "<missing>"}))
            if rel in schema.relation_names:
                if isinstance(st, str) and st in schema.valid_types and not schema.fits(st, schema.domain.get(rel, [])):
                    problems.append(("domain_violation", {"subject_type": st, "expected": schema.domain.get(rel)}))
                if isinstance(ot, str) and ot in schema.valid_types and not schema.fits(ot, schema.range.get(rel, [])):
                    problems.append(("range_violation", {"object_type": ot, "expected": schema.range.get(rel)}))
            C.count("schema_checked", "predicted_triplets", domain)
            for cat, detail in problems:
                C.count("schema", cat, domain)
                C.error(row, "schema", cat, ", ".join(f"{a}={b}" for a, b in detail.items()),
                        None, fmt_triple(p), detail)

    # E4 anchors (alignment shared with the grounding scores)
    gold_a, pred_a, pairs, mg, mp = anchors
    C.count("anchors", "gold", domain, len(gold_a))
    C.count("anchors", "predicted", domain, len(pred_a))
    C.count("anchors", "matched", domain, len(pairs))
    for gi, pi, _ in pairs:
        if gold_a[gi]["type"] != pred_a[pi]["type"]:
            C.count("anchor_errors", "wrong_anchor_type", domain)
            C.error(row, "anchor", "wrong_anchor_type", f"{gold_a[gi]['type']} -> {pred_a[pi]['type']}",
                    gold_a[gi]["text"], pred_a[pi]["text"])
    for gi, g in enumerate(gold_a):
        if gi not in mg:
            C.count("anchor_errors", "missed", domain)
            C.count("missed_anchors_by_type", g["type"], domain)
            C.error(row, "anchor", "missed", g["type"], g["text"], None)
    for pi, p in enumerate(pred_a):
        if pi in mp:
            continue
        if light is None:
            cat = "unmatched"
        else:
            cat = "boundary_mismatch" if check_grounding(p["text"], light)[0] else "hallucinated"
        closest = max(gold_a, key=lambda g: raw_pair_score(g, p), default=None)
        C.count("anchor_errors", cat, domain)
        C.error(row, "anchor", cat, p["type"], closest["text"] if closest else None, p["text"],
                {"closest_gold_anchor": closest["text"] if closest else None})


def relation_table(C, min_support=5):
    rows = []
    for rel in set(C.rel_gold) | set(C.rel_pred):
        g, p = C.rel_gold[rel], C.rel_pred[rel]
        if max(g, p) < min_support:
            continue
        prec = C.rel_tp_pred[rel] / p if p else 0.0
        rec = C.rel_tp_gold[rel] / g if g else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"relation": rel, "gold": g, "predicted": p, "precision": prec, "recall": rec, "f1": f1})
    return sorted(rows, key=lambda r: (r["f1"], -r["gold"], r["relation"]))      # name breaks ties


def error_summary(C):
    return {
        "counts": {k: dict(v) for k, v in C.counts.items()},
        "by_domain": {d: {k: dict(v) for k, v in s.items()} for d, s in sorted(C.by_domain.items())},
        "relations": relation_table(C, min_support=1),
        "relation_confusions": [{"gold": g, "predicted": p, "count": n} for (g, p), n in C.rel_confusion.most_common()],
        "type_confusions": [{"gold": g, "predicted": p, "count": n} for (g, p), n in C.type_confusion.most_common()],
        "type_confusions_by_domain": {d: [{"gold": g, "predicted": p, "count": n} for (g, p), n in c.most_common()]
                                      for d, c in sorted(C.type_confusion_by_domain.items())},
    }


# =============================================================================
# 10. Entity linking (evaluate_linking.py)
# =============================================================================

NONE_ANSWER = "None of the candidates"
PRED_FIELDS = ("prediction", "response", "output", "generated_text", "generation", "answer")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ID_RE = re.compile(r"(?<![\w.])\d+(?![\w.]*\d)")
_NONE_RE = re.compile(r"\bnone\s+of\s+the\s+candidates\b", re.IGNORECASE)
_TRIM = " \t\r\n\"'`.,;:!*"


def parse_linking_output(text, candidates=None):
    """(prediction, format_score): a page ID string, NONE_ANSWER or None; 1.0 exact, 0.5
    recovered from other text, 0.0 no answer / ID not among the candidates."""
    if not isinstance(text, str):
        return None, 0.0
    cleaned = _CODE_FENCE_RE.sub("", _THINK_RE.sub("", text).strip()).strip().strip(_TRIM)
    if cleaned.lower().startswith("answer"):
        cleaned = cleaned[len("answer"):].strip(_TRIM)
    cand = None if candidates is None else {str(c) for c in candidates}

    def check(pred, score):
        if pred != NONE_ANSWER and cand is not None and pred not in cand:
            return pred, 0.0
        return pred, score

    if cleaned.isdigit():
        return check(cleaned, 1.0)
    if cleaned.lower() == NONE_ANSWER.lower():
        return NONE_ANSWER, 1.0
    ids = set(_ID_RE.findall(cleaned))
    has_none = bool(_NONE_RE.search(cleaned))
    if len(ids) == 1 and not has_none:
        return check(ids.pop(), 0.5)
    if has_none and not ids:
        return NONE_ANSWER, 0.5
    return None, 0.0


def category_of(index):
    if isinstance(index, str):
        parts = index.rsplit("_", 2)
        if len(parts) == 3 and parts[2].isdigit():
            return parts[0]
    return None


def get_prediction_text(row, field):
    v = row.get(field) if field else next((row[f] for f in PRED_FIELDS if f in row), None)
    if isinstance(v, list):
        v = v[0] if v else None
    if isinstance(v, dict):
        v = v.get("text") or v.get("content")
    return v


GOLD_KEYS = ("correct_answer", "gold_pageid", "candidates", "label_type", "mention_id", "index", "messages")
_CAND_LINE_RE = re.compile(r"^ID: (\d+) \| ([^|\n]*?)(?: \| .*)?$", re.MULTILINE)


def parse_prompt(messages):
    """Text, mention, resolved name, type and candidate titles from a linking prompt."""
    user = next((m["content"] for m in (messages or []) if m.get("role") == "user"), "")

    def between(start, end):
        i = user.find(start)
        if i < 0:
            return None
        i += len(start)
        j = user.find(end, i)
        return user[i:j if j >= 0 else None].strip()

    def line(label):
        m = re.search(rf"^{re.escape(label)}\s*(.*)$", user, re.MULTILINE)
        return m.group(1).strip() if m else None
    block = between("\nCandidates:\n", "\n\nAnswer:") or ""
    return {"text": between("\nText:\n", "\n\nMention as written:"), "mention": line("Mention as written:"),
            "refers_to": line("Refers to:"), "entity_type": line("Entity type:"),
            "titles": {pid: title.strip() for pid, title in _CAND_LINE_RE.findall(block)}}


def base_name(title):
    return re.sub(r"\s*\(.*?\)\s*$", "", title or "").strip().lower()


def _check_targets(preds, matched, pred_path, how):
    if not any("target" in p for p in preds):
        return
    bad = [(i, p.get("target"), g.get("correct_answer")) for i, (p, g) in enumerate(zip(preds, matched))
           if "target" in p and str(p["target"]).strip() != str(g.get("correct_answer")).strip()]
    if bad:
        raise SystemExit(f"{pred_path}: matched {how}, but {len(bad)} of {len(preds)} rows have a target "
                         f"that differs from the gold correct_answer (e.g. row {bad[0][0]}: target "
                         f"{bad[0][1]!r} vs gold {bad[0][2]!r}). The rows are not aligned: do not rely on "
                         f"row order; give the predictions a mention_id, or index + target.")


MISSING = {"prediction": None, "finish_reason": "missing", "_missing": True}


def attach_gold(preds, gold_rows, pred_path, pred_field=None, match_by_order=False):
    """Match prediction rows to gold rows: by mention_id, else index + target, else (on
    request) row order. Gold rows without a prediction are added as missing (wrong)."""
    if all("correct_answer" in p and "candidates" in p for p in preds):
        return preds, [{k: p.get(k) for k in GOLD_KEYS} for p in preds], "prediction rows", 0, 0
    if gold_rows is None:
        raise SystemExit(f"{pred_path}: the prediction rows have no correct_answer/candidates; "
                         f"pass --linking_gold <linking prompt file>.")
    pick = lambda g: {k: g.get(k) for k in GOLD_KEYS}

    if all("mention_id" in p for p in preds):
        by_id = {g["mention_id"]: g for g in gold_rows}
        missing = [p["mention_id"] for p in preds if p["mention_id"] not in by_id]
        if missing:
            raise SystemExit(f"{pred_path}: {len(missing)} mention_ids are not in the gold file, "
                             f"e.g. {missing[:5]}. Is it the right split?")
        matched = [pick(by_id[p["mention_id"]]) for p in preds]
        _check_targets(preds, matched, pred_path, "by mention_id")
        seen = {p["mention_id"] for p in preds}
        left = [g for g in gold_rows if g["mention_id"] not in seen]
        return (preds + [dict(MISSING) for _ in left], matched + [pick(g) for g in left],
                "--linking_gold (by mention_id)", 0, len(left))

    if not match_by_order and all("index" in p and "target" in p for p in preds):
        groups = defaultdict(list)
        for g in gold_rows:
            groups[(g.get("index"), str(g.get("correct_answer")).strip())].append(g)
        matched, unmatched, ambiguous = [None] * len(preds), [], 0
        by_key = defaultdict(list)
        for i, p in enumerate(preds):
            by_key[(p.get("index"), str(p["target"]).strip())].append(i)
        for key, pos in by_key.items():
            pool = groups.get(key, [])
            if len(pool) < len(pos):
                unmatched += [key] * (len(pos) - len(pool))
                continue
            if len(pool) == 1:
                matched[pos[0]] = pick(pool.pop())
                continue
            ambiguous += len(pos)
            free = list(range(len(pool)))
            cand_sets = [{str(c) for c in g.get("candidates") or []} for g in pool]
            pred_ids = {i: parse_linking_output(get_prediction_text(preds[i], pred_field))[0] for i in pos}
            options = {i: [j for j in free if pred_ids[i] in cand_sets[j]] for i in pos}
            for i in sorted((i for i in pos if options[i]), key=lambda i: len(options[i])):
                j = next((j for j in options[i] if j in free), None)
                if j is not None:
                    free.remove(j)
                    matched[i] = pick(pool[j])
            for i in pos:
                if matched[i] is None:
                    matched[i] = pick(pool[free.pop(0)])
            groups[key] = [pool[j] for j in free]
        if unmatched:
            raise SystemExit(f"{pred_path}: {len(unmatched)} predictions have no gold row with the same index "
                             f"and correct answer, e.g. {unmatched[:3]}. Is it the right split, and is "
                             f"--linking_gold the prompt file these predictions were made from?")
        left = [g for pool in groups.values() for g in pool]
        return (preds + [dict(MISSING) for _ in left], matched + [pick(g) for g in left],
                "--linking_gold (by index + target)", ambiguous, len(left))

    if not match_by_order:
        raise SystemExit(f"{pred_path}: no mention_id, and no index + target to match the predictions to "
                         f"--linking_gold. Add mention_id to the prediction rows, or use --match_by_order if "
                         f"you are sure both files are in the same order.")
    if len(preds) != len(gold_rows):
        raise SystemExit(f"{pred_path}: {len(preds)} predictions vs {len(gold_rows)} gold rows: cannot match by order.")
    matched = [pick(g) for g in gold_rows]
    _check_targets(preds, matched, pred_path, "by row order")
    return preds, matched, "--linking_gold (by row order, checked against target)", 0, 0


def link_prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate_linking(preds, gold, pred_field):
    rows = []
    for p, g in zip(preds, gold):
        text = get_prediction_text(p, pred_field)
        cands = [str(c) for c in (g.get("candidates") or [])]
        pred, fmt = parse_linking_output(text, cands)
        correct_answer = str(g["correct_answer"])
        gold_page = None if g.get("gold_pageid") is None else str(g["gold_pageid"])
        info = g.get("info") or parse_prompt(g.get("messages"))
        in_cands = pred is not None and pred != NONE_ANSWER and pred in set(cands)
        label_type = g.get("label_type") or (
            "in_candidates" if correct_answer != NONE_ANSWER else ("nil_entity" if gold_page is None else "gold_not_retrieved"))
        correct = pred is not None and pred == correct_answer
        gold_kind = {"in_candidates": "entity shown", "nil_entity": "NIL",
                     "gold_not_retrieved": "entity not retrieved"}.get(label_type, label_type)
        if p.get("_missing"):
            pred_kind = "missing"
        elif pred is None:
            pred_kind = "unparseable"
        elif pred == NONE_ANSWER:
            pred_kind = "None"
        elif not in_cands:
            pred_kind = "ID not among candidates"
        else:
            pred_kind = "correct entity" if correct else "wrong entity"
        if correct:
            error_type = None
        elif pred_kind == "missing":
            error_type = "missing_prediction"
        elif pred_kind == "unparseable":
            error_type = "unparseable"
        elif pred_kind == "ID not among candidates":
            error_type = "invalid_id"
        elif label_type == "in_candidates":
            error_type = "missed_entity" if pred_kind == "None" else "wrong_entity"
        else:
            error_type = "linked_nil" if label_type == "nil_entity" else "linked_not_retrieved"
        gold_title = info["titles"].get(correct_answer) if correct_answer != NONE_ANSWER else None
        pred_title = info["titles"].get(pred) if in_cands else None
        same_name = None
        if error_type == "wrong_entity" and gold_title and pred_title:
            same_name = base_name(pred_title) == base_name(gold_title) or (
                bool(info["mention"]) and info["mention"].lower() in pred_title.lower())
        rows.append({
            "mention_id": g.get("mention_id"), "index": g.get("index"),
            "category": g.get("category") or category_of(g.get("index")),
            "label_type": label_type, "entity_type": info["entity_type"],
            "mention": info["mention"], "refers_to": info["refers_to"],
            "coreferent": (None if info["mention"] is None or info["refers_to"] is None
                           else info["mention"] != info["refers_to"]),
            "text": info["text"], "raw_output": text, "prediction": pred, "format_score": fmt,
            "in_candidates": in_cands, "correct_answer": correct_answer, "gold_pageid": gold_page,
            "gold_title": gold_title, "pred_title": pred_title,
            "gold_position": cands.index(correct_answer) + 1 if correct_answer in cands else None,
            "pred_position": cands.index(pred) + 1 if in_cands else None,
            "correct": correct, "outcome": f"{gold_kind} -> {pred_kind}", "gold_kind": gold_kind,
            "pred_kind": pred_kind, "error_type": error_type, "same_name_confusion": same_name,
            "finish_reason": p.get("finish_reason"),
        })

    n = len(rows)
    entity_pred = [r for r in rows if r["prediction"] not in (None, NONE_ANSWER)]
    tp_entity = sum(r["correct"] for r in entity_pred)
    n_gold_page = sum(r["gold_pageid"] is not None for r in rows)
    n_gold_shown = sum(r["correct_answer"] != NONE_ANSWER for r in rows)
    p, rec, f1 = link_prf(tp_entity, len(entity_pred), n_gold_page)
    _, lrec, lf1 = link_prf(tp_entity, len(entity_pred), n_gold_shown)
    none_tp = sum(r["prediction"] == NONE_ANSWER and r["correct_answer"] == NONE_ANSWER for r in rows)
    np_, nr, nf = link_prf(none_tp, sum(r["prediction"] == NONE_ANSWER for r in rows),
                           sum(r["correct_answer"] == NONE_ANSWER for r in rows))

    def acc_by(key):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r["correct"])
        return {str(k): {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
                for k, v in sorted(groups.items(), key=lambda x: str(x[0]))}

    finish = Counter(r["finish_reason"] for r in rows if r["finish_reason"] is not None)
    metrics = {
        "mentions": n, "accuracy": sum(r["correct"] for r in rows) / n if n else 0.0,
        "precision": p, "recall": rec, "f1": f1, "linker_recall": lrec, "linker_f1": lf1,
        "none_precision": np_, "none_recall": nr, "none_f1": nf,
        "counts": {
            "correct": sum(r["correct"] for r in rows),
            "entity_predictions": len(entity_pred),
            "correct_entity_predictions": tp_entity,
            "none_predictions": sum(r["prediction"] == NONE_ANSWER for r in rows),
            "gold_with_wikipedia_page": n_gold_page,
            "gold_page_among_candidates": n_gold_shown,
            "gold_none_of_the_candidates": n - n_gold_shown,
            "unparseable": sum(r["pred_kind"] == "unparseable" for r in rows),
            "missing_prediction": sum(r["pred_kind"] == "missing" for r in rows),
            "id_not_among_candidates": sum(r["prediction"] not in (None, NONE_ANSWER) and not r["in_candidates"] for r in rows),
            "non_exact_format": sum(r["prediction"] is not None and r["format_score"] == 0.5 for r in rows),
            "truncated_finish_reason_length": finish.get("length", 0),
        },
        "accuracy_by_label_type": acc_by("label_type"),
        "accuracy_by_category": acc_by("category"),
    }
    metrics["error_analysis"] = linking_error_analysis(rows, acc_by)
    return metrics, rows


GOLD_KINDS = ("entity shown", "entity not retrieved", "NIL")
PRED_KINDS = ("correct entity", "wrong entity", "None", "ID not among candidates", "unparseable", "missing")
LINK_ERRORS = ("wrong_entity", "missed_entity", "linked_nil", "linked_not_retrieved", "invalid_id", "unparseable",
               "missing_prediction")


def linking_error_analysis(rows, acc_by):
    n = len(rows)
    matrix = {gk: {pk: 0 for pk in PRED_KINDS} for gk in GOLD_KINDS}
    for r in rows:
        matrix.setdefault(r["gold_kind"], {pk: 0 for pk in PRED_KINDS})[r["pred_kind"]] += 1
    errors = Counter(r["error_type"] for r in rows if r["error_type"])
    wrong = [r for r in rows if r["error_type"] == "wrong_entity"]
    with_titles = [r for r in wrong if r["same_name_confusion"] is not None]
    confusions = Counter((r["gold_title"], r["pred_title"]) for r in with_titles)
    by_gold_pos = defaultdict(list)
    for r in rows:
        if r["gold_position"] is not None:
            by_gold_pos[r["gold_position"]].append(r["correct"])
    chosen_pos = Counter(r["pred_position"] for r in rows if r["pred_position"] is not None)
    n_chosen = sum(chosen_pos.values())
    coref = {}
    for flag, name in ((True, "coreferent"), (False, "not_coreferent")):
        sub = [r for r in rows if r["coreferent"] is flag]
        if sub:
            coref[name] = {"n": len(sub), "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4)}
    return {
        "confusion_matrix": matrix,
        "error_types": {e: {"count": errors[e], "share_of_mentions": round(errors[e] / n, 4) if n else 0.0}
                        for e in LINK_ERRORS},
        "errors_total": sum(errors.values()),
        "wrong_entity": {
            "count": len(wrong), "with_titles": len(with_titles),
            "same_name_or_contains_mention": sum(r["same_name_confusion"] for r in with_titles),
            "top_confusions": [{"gold": g, "chosen": c, "count": k} for (g, c), k in confusions.most_common(15)],
        },
        "accuracy_by_gold_position": {str(pos): {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
                                      for pos, v in sorted(by_gold_pos.items())},
        "chosen_position_share": {str(pos): round(k / n_chosen, 4) for pos, k in sorted(chosen_pos.items())},
        "accuracy_by_entity_type": acc_by("entity_type"),
        "accuracy_coreferent": coref,
        "prompt_text_available": any(r["text"] for r in rows),
    }


# =============================================================================
# 11. Pipeline output (pipeline.py / run_gokgc.sh)
# =============================================================================

ROLES = ("subject", "relation", "object")
TRIPLET_FIELDS = ("subject_grounding", "subject", "subject_type", "relation_grounding", "relation",
                  "object_grounding", "object", "object_type")


def span_key(span):
    return json.dumps([list(map(int, s)) for s in (span or [])])


def run_folders(run_dir):
    """Folders with a triplets.jsonl: run_dir itself or its category subfolders."""
    if os.path.exists(os.path.join(run_dir, "triplets.jsonl")):
        return [run_dir]
    found = sorted(os.path.join(run_dir, d) for d in os.listdir(run_dir)
                   if os.path.exists(os.path.join(run_dir, d, "triplets.jsonl")))
    if not found:
        raise SystemExit(f"--run_dir {run_dir}: no triplets.jsonl in it or in its subfolders. "
                         f"Point it at a pipeline output folder (one category) or the folder above them.")
    return found


def doc_anchors(triplets):
    """One anchor per distinct (text, type, span) of the triplets' groundings."""
    seen, anchors = set(), []
    for t in triplets:
        mentions = t.get("mentions") or [{f"{r}_span": (t.get(f"{r}_grounding") or {}).get("span") for r in ROLES}]
        for m in mentions:
            for role in ROLES:
                g = t.get(f"{role}_grounding") or {}
                span = m.get(f"{role}_span") or g.get("span") or []
                key = (g.get("anchor_text"), g.get("anchor_type"), json.dumps(span))
                if g.get("anchor_text") and key not in seen:
                    seen.add(key)
                    anchors.append({"anchor_text": g["anchor_text"], "anchor_type": g.get("anchor_type"), "span": span})
    return sorted(anchors, key=lambda a: a["span"][0][0] if a["span"] else float("inf"))


def collect_run(run_dir, source_by_index):
    """Pipeline output -> (prediction rows for the extraction scores, linking rows or None,
    pipeline health)."""
    preds, link_rows = [], []
    health = Counter()
    folders = run_folders(run_dir)
    for folder in folders:
        windows = defaultdict(list)
        ep = os.path.join(folder, "extraction_predictions.jsonl")
        if os.path.exists(ep):
            for w in read_jsonl(ep):
                windows[w["doc_id"]].append(w)
                health["windows"] += 1
                health[f"windows_{w.get('status')}"] += 1
                health["windows_truncated"] += w.get("finish_reason") == "length"
        for row in read_jsonl(os.path.join(folder, "triplets.jsonl")):
            doc_id = row["doc_id"]
            triplets = row.get("triplets") or []
            rec = source_by_index.get(doc_id) or {}
            pred = {"anchors": doc_anchors(triplets),
                    "triplets": [{k: ({"anchor_text": t[k].get("anchor_text"), "anchor_type": t[k].get("anchor_type")}
                                      if k.endswith("_grounding") and isinstance(t.get(k), dict) else t.get(k))
                                  for k in TRIPLET_FIELDS} for t in triplets]}
            truncated = any(w.get("finish_reason") == "length" for w in windows.get(doc_id, []))
            preds.append({"index": doc_id, "category": rec.get("category") or os.path.basename(folder),
                          "prediction": json.dumps(pred, ensure_ascii=False),
                          "finish_reason": "length" if truncated else "stop", "run_folder": folder})
        lp = os.path.join(folder, "linking_predictions.jsonl")
        if os.path.exists(lp):
            link_rows += read_jsonl(lp)
    health["folders"] = len(folders)
    health["documents"] = len(preds)
    has_linking = any(os.path.exists(os.path.join(f, "linking_predictions.jsonl")) for f in folders)
    return preds, (link_rows if has_linking else None), dict(health)


def context(text, span, width=90):
    if not text or not span:
        return None
    s, e = span[0][0], span[-1][1]
    a, b = max(0, s - width), min(len(text), e + width)
    return ("..." if a else "") + text[a:s] + "[[" + text[s:e] + "]]" + text[e:b] + ("..." if b < len(text) else "")


def pipeline_linking(link_rows, source_by_index):
    """Pipeline linking rows + gold entity anchors (matched by span) -> (prediction rows,
    gold rows) for evaluate_linking, and the end-to-end counts."""
    gold_by_doc = {}
    for idx, rec in source_by_index.items():
        g = {}
        for a in maybe_json(rec.get("anchors")) or []:
            if isinstance(a, dict) and a.get("anchor_type") == "entity" and a.get("span"):
                g.setdefault(span_key(a["span"]), a)
        gold_by_doc[idx] = g
    docs = {r["doc_id"] for r in link_rows}
    preds, golds, unscored = [], [], []
    for r in link_rows:
        ga = gold_by_doc.get(r["doc_id"], {}).get(span_key(r.get("span")))
        shown = [str(c) for c in r.get("candidates") or []]
        link = r.get("link") or {}
        if ga is None:
            unscored.append(r)
            continue
        pid, qid = ga.get("wikipedia_pageid"), ga.get("wikidata_id")
        ids = [str(c) for c in r.get("candidate_ids") or []]
        qids = r.get("candidate_qids") or [None] * len(ids)
        correct = next((s for s, i, q in zip(shown, ids, qids)
                        if (pid is not None and i == str(pid)) or (qid and q == qid)), NONE_ANSWER)
        label = "in_candidates" if correct != NONE_ANSWER else ("nil_entity" if pid is None and not qid else "gold_not_retrieved")
        rec = source_by_index.get(r["doc_id"]) or {}
        golds.append({"mention_id": r.get("mention_id"), "index": r["doc_id"], "category": rec.get("category"),
                      "correct_answer": correct, "gold_pageid": pid if pid is not None else qid,
                      "candidates": shown, "label_type": label,
                      "info": {"text": context(rec.get("input_text"), r.get("span")),
                               "mention": r.get("anchor_text"), "refers_to": r.get("mention"),
                               "entity_type": r.get("entity_type"),
                               "titles": dict(zip(shown, [t or "" for t in r.get("candidate_titles") or []]))}})
        if not shown:   # no candidates: the pipeline links nothing, i.e. "None of the candidates"
            preds.append({"prediction": NONE_ANSWER, "finish_reason": "no_candidates"})
        elif link.get("status") == "failed_request":
            preds.append({"prediction": None, "finish_reason": "failed_request"})
        else:
            preds.append({"prediction": r.get("prediction"), "finish_reason": r.get("finish_reason")})

    # end to end: every gold entity mention of the evaluated documents
    gold_all = [a for d in docs for a in gold_by_doc.get(d, {}).values()]
    gold_page = sum(a.get("wikipedia_pageid") is not None or bool(a.get("wikidata_id")) for a in gold_all)
    found = {(r["doc_id"], span_key(r.get("span"))) for r in link_rows}
    extracted = sum((d, k) in found for d in docs for k in gold_by_doc.get(d, {}))
    predicted_links = [r for r in link_rows if (r.get("link") or {}).get("id") is not None]
    correct = 0
    for r in predicted_links:
        ga = gold_by_doc.get(r["doc_id"], {}).get(span_key(r.get("span")))
        if ga is None:
            continue
        lid, lq = str(r["link"]["id"]), r["link"].get("qid")
        if (ga.get("wikipedia_pageid") is not None and lid == str(ga["wikipedia_pageid"])) or \
                (ga.get("wikidata_id") and (lq == ga["wikidata_id"] or lid == ga["wikidata_id"])):
            correct += 1
    p, rcl, f1 = link_prf(correct, len(predicted_links), gold_page)
    e2e = {"documents": len(docs), "gold_entity_mentions": len(gold_all), "gold_with_page": gold_page,
           "gold_mentions_extracted": extracted, "predicted_mentions": len(link_rows),
           "predicted_mentions_without_gold_anchor": len(unscored),
           "predicted_links": len(predicted_links), "correct_links": correct,
           "precision": p, "recall": rcl, "f1": f1,
           "unscored_examples": [{"doc_id": r["doc_id"], "anchor_text": r.get("anchor_text"), "span": r.get("span"),
                                  "linked_to": (r.get("link") or {}).get("title")} for r in unscored[:20]]}
    return preds, golds, e2e


# =============================================================================
# 12. Text report
# =============================================================================

def f3(x):
    return "   n/a" if x is None else f"{x:6.3f}"


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   n/a"


HEAD_COLS = ["par-F1", "str-F1", "ex-F1", "typeF1", "SS", "anchF1", "ground", "conf"]


def headline(g):
    t, o, gr, sc = g["triples"], g["oskgc"] or {}, g["grounding"] or {}, g["schema"] or {}
    det = gr.get("anchor_detection") or {}
    return [t["partial"]["f1"], t["strict"]["f1"], t["exact"]["f1"], o.get("type_f1"), o.get("ss"),
            det.get("f1") if det else None, gr.get("grounding_rate") if gr else None,
            sc.get("conformant_rate") if sc else None]


def render_scores(res, settings):
    L, o = [], res["overall"]
    L += [f"entries: {o['n_entries']}   health: {o['health']}", ""]
    t = o["triples"]
    L += ["[1] Triple scores (AEVS Partial / Strict / Exact)", "-" * 70, f"{'':10s} {'P':>7s} {'R':>7s} {'F1':>7s}"]
    for k in ("partial", "strict", "exact"):
        L.append(f"{k:10s} {t[k]['precision']:7.3f} {t[k]['recall']:7.3f} {t[k]['f1']:7.3f}")
    L += [f"exact: correct={t['exact']['correct']} possible={t['exact']['possible']} actual={t['exact']['actual']}", ""]

    L += ["[2] OSKGC scores (macro over entries; empty/missing predictions count as 0)", "-" * 70]
    for label, key in (("all entries", "oskgc"), ("original rows only*", "oskgc_original_rows_only")):
        m = o[key]
        if m is None:
            L.append(f"{label:22s} n/a")
            continue
        v = {k: ("n/a" if m[k] is None else f"{m[k]:.3f}") for k in OSKGC_KEYS}
        L.append(f"{label:22s} n={m['n_entries']:5d}  triple P/R/F1 {v['triplet_p']}/{v['triplet_r']}/{v['triplet_f1']}"
                 f"  type P/R/F1 {v['type_p']}/{v['type_r']}/{v['type_f1']}  subjF1 {v['subj_f1']} objF1 {v['obj_f1']}"
                 f"  SS_h {v['ss_h']} SS_t {v['ss_t']} SS {v['ss']}")
    L += ["* as oskgc_evaluation.py: only entries with at least one fully typed predicted triple;",
          "  use this row to compare with numbers from the original OSKGC script.", ""]

    g = o["grounding"]
    L += ["[3] Grounding (anchors)", "-" * 70]
    if g is None:
        L.append("n/a (no anchors in gold or predictions)")
    else:
        d = g.get("anchor_detection")
        if d:
            L.append(f"anchor detection  P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f}"
                     f"  (TP={d['tp']} FP={d['fp']} FN={d['fn']})")
            for ty, v in (g.get("anchor_recall_by_gold_type") or {}).items():
                L.append(f"  recall {ty:9s} {v['recall']:.3f}  ({v['found']}/{v['total']})")
            L.append(f"anchor-type accuracy given detected: {g['anchor_type_accuracy_given_detected']:.3f}")
        else:
            L.append("anchor detection: n/a (gold has no anchors)")
        if g.get("grounding_rate") is not None:
            L.append(f"predicted anchors found in input text: {g['grounding_rate']:.3f} (of {g['predicted_anchors']}); "
                     f"unmatched: {g['unmatched_boundary_mismatch']} cut differently, {g['unmatched_hallucinated']} not in text")
        else:
            L.append("grounding in input text: n/a (no input_text; pass --source)")
    L.append("")

    sc = o["schema"]
    L += ["[4] Schema conformance of predicted triplets (micro over triplets)", "-" * 70]
    if sc is None:
        L.append("n/a (no schema; pass --source with relations)")
    else:
        L.append(f"predicted triplets: {sc['predicted_triplets']}")
        for k in ("relation_ok", "subject_type_ok", "object_type_ok", "domain_ok", "range_ok", "conformant"):
            L.append(f"  {k + '_rate':22s} {sc[k + '_rate']:.3f}")
        if res["top_out_of_schema_relations"]:
            L.append("  most common out-of-schema relations: " +
                     ", ".join(f"{k} ({v})" for k, v in res["top_out_of_schema_relations"][:8]))
        if res["top_out_of_schema_types"]:
            L.append("  most common invalid/missing types: " +
                     ", ".join(f"{k} ({v})" for k, v in res["top_out_of_schema_types"][:8]))
    L.append("")

    L += ["[5] Recall by relation_cue (exact match)", "-" * 70]
    if o["recall_by_relation_cue"]:
        for c, v in o["recall_by_relation_cue"].items():
            L.append(f"  {c:11s} gold={v['gold_triplets']:5d}  exact recall={v['exact_recall']:.3f}  aligned={v['aligned_share']:.3f}")
    else:
        L.append("n/a (gold triplets have no relation_cue)")
    L.append("")

    head = f"{'group':32s} {'n':>5s} " + " ".join(f"{c:>6s}" for c in HEAD_COLS)
    for title, key in (("By domain", "by_domain"), ("By gold triple count", "by_num_triples")):
        L += [title, head, "-" * len(head)]
        for k, gr in res[key].items():
            L.append(f"{k:32s} {gr['n_entries']:5d} " + " ".join(f3(x) for x in headline(gr)))
        L.append("")
    L += ["Columns: Partial/Strict/Exact triple F1, OSKGC typing F1 and SS (all entries), anchor detection F1,",
          "share of predicted anchors found in the text, share of fully schema-conformant predicted triplets.",
          "Domain x triple-count breakdown and per-type tables: scores.json.", ""]
    return L


def render_errors(C, k, seed):
    rng = random.Random(seed)
    L, c = [], C.counts
    n_gold = sum(c["triples"][x] for x in GOLD_SIDE)
    n_pred = c["pred_side"]["paired"] + c["pred_side"]["spurious"]

    def examples(level, category, sub=None):
        pool = [e for e in C.errors if e["level"] == level and e["category"] == category
                and (sub is None or e["subcategory"] == sub)]
        return rng.sample(pool, min(k, len(pool)))

    def show(ex):
        for e in ex:
            L.append(f"    #{e['index']}  ({e['domain']})")
            if e["input_text"]:
                L.append(f"      text: {e['input_text']}")
            if e["gold"] is not None:
                L.append(f"      gold: {e['gold']}")
            if e["prediction"] is not None:
                L.append(f"      pred: {e['prediction']}")
            if e["subcategory"]:
                L.append(f"      note: {e['subcategory']}")

    L += [f"examples per category: {k} (random, seed {seed})", ""]
    L += ["[E1] Triples: every gold triple is in exactly one bucket", "-" * 70]
    for x in GOLD_SIDE:
        L.append(f"  {x:10s} {c['triples'][x]:6d}  {pct(c['triples'][x], n_gold)} of {n_gold} gold triples")
    L += [f"  spurious   {c['pred_side']['spurious']:6d}  {pct(c['pred_side']['spurious'], n_pred)} of {n_pred} predicted triples", ""]
    if c["wrong_elements"]:
        L.append("  Wrong paired triples, by which elements differ:")
    for cat, n in c["wrong_elements"].most_common():
        L.append(f"    {cat:28s} {n:6d}  {pct(n, c['triples']['wrong'])}")
    for x in ("subject", "object"):
        if c[f"{x}_value_difference"]:
            L.append(f"  How wrong {x} values differ:  " +
                     ", ".join(f"{a} {b}" for a, b in c[f"{x}_value_difference"].most_common()))
    L += ["  (format_only: same letters/digits or same date; boundary: one contains the other;",
          "   partial: some shared words; different: no overlap)", ""]
    if c["spurious"]:
        L.append("  Spurious predicted triples:")
        for sub, n in c["spurious"].most_common():
            L.append(f"    {sub:28s} {n:6d}  {pct(n, c['pred_side']['spurious'])}")
        L.append("")
    if c["missed_by_cue"]:
        L.append("  Missed gold triples by relation_cue (share of that cue's gold triples):")
        for cue, n in c["missed_by_cue"].most_common():
            total = n + c["paired_by_cue"][cue]
            L.append(f"    {cue:12s} {n:6d} missed of {total}  ({pct(n, total)})")
        L.append("")
    L.append("  Examples")
    for cat, _ in c["wrong_elements"].most_common():
        L.append(f"  -- {cat}")
        show(examples("triple", cat))
    for cat in ("reversed", "missed"):
        if c["triples"][cat]:
            L.append(f"  -- {cat}")
            show(examples("triple", cat))
    for sub, _ in c["spurious"].most_common():
        L.append(f"  -- spurious: {sub}")
        show(examples("triple", "spurious", sub))
    L.append("")

    nt = sum(c["types"].values())
    kinds = ("exact", "too_general", "too_specific", "sibling", "unrelated", "out_of_schema", "literal", "missing")
    L += ["[E2] Types of paired triples whose subject/object value matches", "-" * 70]
    for rel in kinds:
        if c["types"][rel]:
            L.append(f"  {rel:14s} {c['types'][rel]:6d}  {pct(c['types'][rel], nt)}"
                     f"   (subject {c['types_subject'][rel]}, object {c['types_object'][rel]})")
    if C.type_confusion:
        L.append("  Most common gold -> predicted type confusions:")
        for (g, p), n in C.type_confusion.most_common(20):
            L.append(f"    {n:5d}  {g:28s} -> {p}")
    L.append("  Examples")
    for rel in kinds[1:]:
        if c["types"][rel]:
            L.append(f"  -- {rel}")
            show(examples("type", rel))
    L.append("")

    ns = c["schema_checked"]["predicted_triplets"]
    cats = ("relation_not_in_schema", "subject_type_invalid", "object_type_invalid", "domain_violation", "range_violation")
    L += ["[E3] Schema violations of predicted triplets", "-" * 70]
    if not ns:
        L.append("  n/a (no schema in the source)")
    else:
        for cat in cats:
            L.append(f"  {cat:24s} {c['schema'][cat]:6d}  {pct(c['schema'][cat], ns)} of {ns} predicted triplets")
        L.append("  Examples")
        for cat in cats:
            if c["schema"][cat]:
                L.append(f"  -- {cat}")
                show(examples("schema", cat))
    L.append("")

    a = c["anchors"]
    L += ["[E4] Anchors", "-" * 70]
    if not a["gold"] and not a["predicted"]:
        L.append("  n/a (no anchors in gold or predictions)")
    else:
        L.append(f"  gold {a['gold']}, predicted {a['predicted']}, matched {a['matched']}")
        for cat in ("missed", "boundary_mismatch", "hallucinated", "unmatched", "wrong_anchor_type"):
            if c["anchor_errors"][cat]:
                base = a["gold"] if cat == "missed" else (a["matched"] if cat == "wrong_anchor_type" else a["predicted"])
                L.append(f"  {cat:20s} {c['anchor_errors'][cat]:6d}  {pct(c['anchor_errors'][cat], base)}")
        if c["missed_anchors_by_type"]:
            L.append("  missed gold anchors by type: " +
                     ", ".join(f"{t} {n}" for t, n in c["missed_anchors_by_type"].most_common()))
        L.append("  Examples (gold = closest gold anchor for unmatched predictions)")
        for cat in ("missed", "boundary_mismatch", "hallucinated", "wrong_anchor_type"):
            if c["anchor_errors"][cat]:
                L.append(f"  -- {cat}")
                show(examples("anchor", cat))
    L.append("")

    L += ["[E5] Relations (exact match) with at least 5 gold or predicted triples, worst F1 first", "-" * 70,
          f"  {'relation':32s} {'gold':>6s} {'pred':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}"]
    for r in relation_table(C)[:25]:
        L.append(f"  {r['relation']:32s} {r['gold']:6d} {r['predicted']:6d} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f}")
    if C.rel_confusion:
        L.append("  Most common gold -> predicted relation confusions (paired triples):")
        for (g, p), n in C.rel_confusion.most_common(15):
            L.append(f"    {n:5d}  {g:30s} -> {p}")
    L.append("")

    head = (f"  {'domain':24s} {'gold':>5s} {'correct':>8s} {'wrong':>6s} {'revers':>6s} {'missed':>6s} "
            f"{'spur':>5s} {'typeErr':>7s} {'schema':>6s} {'anchMiss':>8s} {'halluc':>6s}")
    L += ["[E6] By domain (counts)", "-" * len(head), head]
    for d in sorted(C.by_domain):
        b = C.by_domain[d]
        g = sum(b["triples"][x] for x in GOLD_SIDE)
        type_err = sum(v for kk, v in b["types"].items() if kk != "exact")
        L.append(f"  {d:24s} {g:5d} {b['triples']['correct']:8d} {b['triples']['wrong']:6d} "
                 f"{b['triples']['reversed']:6d} {b['triples']['missed']:6d} {b['pred_side']['spurious']:5d} "
                 f"{type_err:7d} {sum(b['schema'].values()):6d} {b['anchor_errors']['missed']:8d} "
                 f"{b['anchor_errors']['hallucinated']:6d}")
    L += ["", "All errors with full detail: errors.jsonl / errors.csv (filter by level, category, domain).", ""]
    return L


def render_linking(m, rows, source, n_examples, e2e=None):
    c = m["counts"]
    L = [f"gold from: {source}", f"mentions:  {m['mentions']}", ""]
    if e2e:
        L += ["[L0] End to end (pipeline): extraction and linking together", "-" * 70,
              f"  gold entity mentions {e2e['gold_entity_mentions']} ({e2e['gold_with_page']} with a page), "
              f"extracted with the same span {e2e['gold_mentions_extracted']} "
              f"({pct(e2e['gold_mentions_extracted'], e2e['gold_entity_mentions']).strip()})",
              f"  predicted mentions {e2e['predicted_mentions']}, of which without a gold entity anchor "
              f"{e2e['predicted_mentions_without_gold_anchor']} (not scored below)",
              f"  precision {e2e['precision']:.4f} ({e2e['correct_links']}/{e2e['predicted_links']} predicted links correct)",
              f"  recall    {e2e['recall']:.4f} ({e2e['correct_links']}/{e2e['gold_with_page']} gold mentions with a page)",
              f"  f1        {e2e['f1']:.4f}", "",
              "[L1] Linker, on the predicted mentions that match a gold entity anchor", "-" * 70]
    L += [f"  accuracy        {m['accuracy']:.4f}   ({c['correct']}/{m['mentions']})",
          f"  precision       {m['precision']:.4f}   ({c['correct_entity_predictions']}/{c['entity_predictions']} entity predictions)",
          f"  recall          {m['recall']:.4f}   ({c['correct_entity_predictions']}/{c['gold_with_wikipedia_page']} mentions with a Wikipedia page)",
          f"  f1              {m['f1']:.4f}",
          f"  linker recall   {m['linker_recall']:.4f}   ({c['correct_entity_predictions']}/{c['gold_page_among_candidates']} mentions with the gold page shown)",
          f"  linker f1       {m['linker_f1']:.4f}", "",
          f"  'None of the candidates': precision {m['none_precision']:.4f}, recall {m['none_recall']:.4f}, "
          f"f1 {m['none_f1']:.4f}  ({c['none_predictions']} predicted, {c['gold_none_of_the_candidates']} correct answers)",
          f"  missing predictions: {c['missing_prediction']} | unparseable: {c['unparseable']} | ID not among candidates: "
          f"{c['id_not_among_candidates']} | non-exact format: {c['non_exact_format']} | truncated: {c['truncated_finish_reason_length']}",
          "", "  accuracy by label_type:"]
    L += [f"    {k:<20} {v['accuracy']:.4f}  (n={v['n']})" for k, v in m["accuracy_by_label_type"].items()]
    worst = sorted(m["accuracy_by_category"].items(), key=lambda kv: kv[1]["accuracy"])[:5]
    L += ["", f"  lowest accuracy by category ({len(m['accuracy_by_category'])} categories, all in scores.json):"]
    L += [f"    {k:<24} {v['accuracy']:.4f}  (n={v['n']})" for k, v in worst]

    ea = m["error_analysis"]
    L += ["", "[L2] Linking errors", "-" * 70, "  Confusion matrix (rows: correct answer, columns: model answer)"]
    short = {"correct entity": "correct", "wrong entity": "wrong", "None": "None",
             "ID not among candidates": "bad ID", "unparseable": "unparsed", "missing": "missing"}
    L.append(f"  {'':<22}" + "".join(f"{short[pk]:>10}" for pk in PRED_KINDS) + f"{'total':>10}")
    for gk, row in ea["confusion_matrix"].items():
        L.append(f"  {gk:<22}" + "".join(f"{row[pk]:>10}" for pk in PRED_KINDS) + f"{sum(row.values()):>10}")
    L += ["", f"  Error types ({ea['errors_total']} errors):"]
    expl = {"wrong_entity": "chose another shown candidate", "missed_entity": "said None, gold was shown",
            "linked_nil": "chose a candidate, entity is NIL", "linked_not_retrieved": "chose a candidate, gold not retrieved",
            "invalid_id": "ID not among the candidates", "unparseable": "no answer could be read",
            "missing_prediction": "no prediction row for this mention"}
    for e, v in ea["error_types"].items():
        L.append(f"    {e:22} {v['count']:>6}  ({v['share_of_mentions']:.1%} of mentions)  {expl[e]}")
    w = ea["wrong_entity"]
    if w["count"] and w["with_titles"]:
        L += ["", f"  Wrong entities: {w['count']}",
              f"    same name with another qualifier, or contains the mention: {w['same_name_or_contains_mention']} "
              f"of {w['with_titles']} ({w['same_name_or_contains_mention'] / w['with_titles']:.0%})",
              "    most frequent confusions (gold -> chosen):"]
        L += [f"      {x['count']:>4}  {x['gold']}  ->  {x['chosen']}" for x in w["top_confusions"][:10]]
    if ea["accuracy_by_gold_position"]:
        L += ["", "  Position in the candidate list (1 = first shown)",
              "    accuracy when the gold candidate is at position: " +
              "  ".join(f"{p}:{v['accuracy']:.2f}" for p, v in ea["accuracy_by_gold_position"].items()),
              "    share of chosen candidates at position:          " +
              "  ".join(f"{p}:{v:.2f}" for p, v in ea["chosen_position_share"].items())]
    types = ea["accuracy_by_entity_type"]
    if types and list(types) != ["None"]:
        worst = sorted(((k, v) for k, v in types.items() if v["n"] >= 5), key=lambda kv: kv[1]["accuracy"])[:8]
        if worst:
            L += ["", f"  Lowest accuracy by entity type (n >= 5; {len(types)} types, all in scores.json):"]
            L += [f"    {k:<36} {v['accuracy']:.4f}  (n={v['n']})" for k, v in worst]
    if ea["accuracy_coreferent"]:
        L += ["", "  Coreferent mentions (mention as written differs from the name it refers to):"]
        L += [f"    {k:<16} {v['accuracy']:.4f}  (n={v['n']})" for k, v in ea["accuracy_coreferent"].items()]
    if n_examples and ea["prompt_text_available"]:
        L += ["", f"  Examples (up to {n_examples} per error type):"]
        for e in LINK_ERRORS:
            ex = [r for r in rows if r["error_type"] == e][:n_examples]
            if not ex:
                continue
            L += ["", f"  --- {e} ---"]
            for r in ex:
                L.append(f"  [{r['mention_id']}] {r['text']}")
                L.append(f"      mention: {r['mention']!r} -> {r['refers_to']!r} | type: {r['entity_type']}")
                gold = r["gold_title"] or ("(not among the candidates)" if r["gold_pageid"] else "(NIL)")
                chosen = r["pred_title"] or r["prediction"] or "(unparseable)"
                L.append(f"      gold: {gold} [{r['correct_answer']}] | chosen: {chosen} | raw output: {(r['raw_output'] or '')[:80]!r}")
    elif not ea["prompt_text_available"]:
        L += ["", "  (No prompt text available: titles, types and examples need the gold rows' 'messages'.)"]
    L.append("")
    return L


# =============================================================================
# 13. Extraction evaluation: scores + error analysis in one pass
# =============================================================================

def evaluate_extraction(pred_rows, source, hierarchy_xml, do_dates):
    preds, dup = {}, 0
    for r in pred_rows:
        if r.get("index") in preds:
            dup += 1
            continue
        preds[r.get("index")] = r
    warnings_ = []
    if dup:
        warnings_.append(f"{dup} duplicate prediction rows (same index); kept the first of each.")
    if source is not None:
        src_idx = {r.get("index") for r in source}
        extra = [i for i in preds if i not in src_idx]
        if extra:
            warnings_.append(f"{len(extra)} prediction rows have no source record and are ignored, e.g. {extra[:5]}")
        records = source
    else:
        records = list(preds.values())

    global_hier = parse_hierarchy_file(hierarchy_xml) if hierarchy_xml else None
    flags = {"gold_has_anchors": False, "pred_has_anchors": False, "has_input_text": False, "gold_has_cue": False,
             "has_schema": False, "has_hierarchy": bool(global_hier), "gold_has_types": False}
    multi_parent = set()

    # pass 1: parse, normalize
    items = []
    for rec in records:
        idx = rec.get("index")
        prow = preds.get(idx)
        missing = prow is None
        if source is not None:
            gold_obj = {"anchors": maybe_json(rec.get("anchors")) or [], "triplets": maybe_json(rec.get("triplets")) or []}
            input_text = rec.get("input_text")
            schema = get_schema(rec) if rec.get("relations") is not None else None
        else:
            gold_obj = parse_model_json(rec.get("target")) or {}
            input_text, schema = None, None
        gold_tr, gold_an = triplet_dicts(gold_obj), anchor_dicts(gold_obj)
        pred_obj = None if missing else parse_model_json(prow.get("prediction"))
        unparseable = (not missing) and pred_obj is None
        pred_obj = pred_obj or {}
        pred_tr, pred_an = triplet_dicts(pred_obj), anchor_dicts(pred_obj)

        flags["gold_has_anchors"] |= bool(gold_an)
        flags["pred_has_anchors"] |= bool(pred_an)
        flags["has_input_text"] |= input_text is not None
        flags["gold_has_cue"] |= any("relation_cue" in t for t in gold_tr)
        flags["gold_has_types"] |= any(isinstance(t.get("subject_type"), str) and t.get("subject_type") for t in gold_tr)
        flags["has_schema"] |= schema is not None
        if schema is not None:
            flags["has_hierarchy"] |= schema.has_hierarchy
            multi_parent |= schema.multi_parent

        category = rec.get("category") or (prow or {}).get("category")
        domain, n = parse_category(category, fallback_n=len(gold_tr))
        if gold_tr and n != len(gold_tr):
            n = len(gold_tr)
        items.append({"index": idx, "prow": prow, "missing": missing, "unparseable": unparseable,
                      "gold_tr": gold_tr, "gold_an": gold_an, "pred_tr": pred_tr, "pred_an": pred_an,
                      "input_text": input_text, "schema": schema, "category": category, "domain": domain, "n": n,
                      "ref": [normalize_triple(fmt_triple(t, False)) for t in gold_tr],
                      "cand": [normalize_triple(fmt_triple(t, False)) for t in pred_tr]})

    date_info = None
    if do_dates:
        if dateparser is None:
            raise SystemExit("--normalize_dates needs python-dateutil: pip install python-dateutil")
        refs, n_ref = normalize_dates([it["ref"] for it in items])
        cands, n_cand = normalize_dates([it["cand"] for it in items])
        for it, r, c in zip(items, refs, cands):
            it["ref"], it["cand"] = r, c
        date_info = {"gold_converted": n_ref, "pred_converted": n_cand}

    # pass 2: align once, score, analyse errors
    rows, entries, C = [], [], Collector()
    type_tp, type_fp, type_fn = defaultdict(int), defaultdict(int), defaultdict(int)
    type_ss, type_display = defaultdict(list), {}
    for it in items:
        pairs, alignment = align_entry(it["ref"], it["cand"])
        e = {"ref": it["ref"], "cand": it["cand"], "pairs": pairs, "alignment": alignment}
        entries.append(e)
        schema, gold_tr, pred_tr = it["schema"], it["gold_tr"], it["pred_tr"]
        hier = global_hier or (schema.oskgc_hierarchy() if schema is not None else ({}, {}, {}))

        g_all, p_all = to_oskgc(gold_tr, False), to_oskgc(pred_tr, False)
        if g_all:
            osk_m, per_type = oskgc_row(p_all, g_all, hier)
            if per_type is None:
                for t in g_all:
                    for ty in (t["subjectType"], t["objectType"]):
                        if ty:
                            type_fn[ty.lower().strip()] += 1
                            type_display.setdefault(ty.lower().strip(), ty)
                    type_ss[t["subjectType"].lower().strip()].append(0.0)
                    type_ss[t["objectType"].lower().strip()].append(0.0)
            else:
                for src, dst in ((per_type["tp"], type_tp), (per_type["fp"], type_fp), (per_type["fn"], type_fn)):
                    for k, v in src.items():
                        dst[k] += v
                for k, v in per_type["ss"].items():
                    type_ss[k].extend(v)
                for k, v in per_type["display"].items():
                    type_display.setdefault(k, v)
            g_t, p_t = to_oskgc(gold_tr, True), to_oskgc(pred_tr, True)
            osk_orig = oskgc_row(p_t, g_t, hier)[0] if (g_t and p_t) else None
        else:
            osk_m, osk_orig = None, None

        grow, anchors = grounding_row(it["pred_an"], it["gold_an"], it["input_text"])
        rows.append({"index": it["index"], "category": it["category"], "domain": it["domain"], "n_triples": it["n"],
                     "oskgc": osk_m, "oskgc_orig": osk_orig, "grounding": grow,
                     "schema": schema_row(pred_tr, schema), "cue": cue_row(gold_tr, e),
                     "health": {"missing_prediction": int(it["missing"]), "unparseable": int(it["unparseable"]),
                                "empty": int(not pred_tr), "no_gold_triplets": int(not gold_tr),
                                "truncated": int((it["prow"] or {}).get("finish_reason") == "length")}})
        paths = hier[0]
        analyse_row({"index": it["index"], "domain": it["domain"], "n_triples": len(gold_tr) or it["n"],
                     "input_text": it["input_text"]}, gold_tr, pred_tr, e, anchors, schema, paths, C)

    n_missing = sum(r["health"]["missing_prediction"] for r in rows)
    if n_missing:
        warnings_.append(f"{n_missing} of {len(rows)} source rows have no prediction; scored as empty extractions.")
    if multi_parent:
        warnings_.append(f"types with more than one parent in a hierarchy (first parent kept): {sorted(multi_parent)}")

    groups = {"by_domain": defaultdict(list), "by_num_triples": defaultdict(list),
              "by_domain_and_num_triples": defaultdict(list)}
    for i, r in enumerate(rows):
        groups["by_domain"][r["domain"]].append(i)
        groups["by_num_triples"][str(r["n_triples"])].append(i)
        groups["by_domain_and_num_triples"][f"{r['domain']}__{r['n_triples']}"].append(i)
    result = {"overall": aggregate(range(len(rows)), rows, entries, flags)}
    for g, d in groups.items():
        result[g] = {k: aggregate(v, rows, entries, flags) for k, v in sorted(d.items(), key=lambda kv: (len(kv[0]), kv[0]))}

    per_type_typing = []
    for t in sorted({k for k in list(type_tp) + list(type_fn)}, key=lambda t: (-(type_tp[t] + type_fn[t]), str(t))):
        if t:
            per_type_typing.append({"type": type_display.get(t, t), "support": type_tp[t] + type_fn[t],
                                    **prf_counts(type_tp[t], type_fp[t], type_fn[t])})
    bad_rel, bad_type = defaultdict(int), defaultdict(int)
    for r in rows:
        if r["schema"]:
            for k, v in r["schema"]["out_of_schema_relations"].items():
                bad_rel[k] += v
            for k, v in r["schema"]["out_of_schema_types"].items():
                bad_type[k] += v
    result["per_entity_type_typing"] = per_type_typing
    result["per_entity_type_ss"] = [{"type": type_display.get(t, t), "support": len(v), "avg_ss": sum(v) / len(v)}
                                    for t, v in sorted(type_ss.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))) if t and v]
    result["predicted_types_with_zero_gold_support"] = [{"type": type_display.get(t, t), "predicted_count": type_fp[t]}
                                                        for t in type_fp if t and (type_tp[t] + type_fn[t]) == 0]
    result["top_out_of_schema_relations"] = sorted(bad_rel.items(), key=lambda kv: -kv[1])[:25]
    result["top_out_of_schema_types"] = sorted(bad_type.items(), key=lambda kv: -kv[1])[:25]
    result["available"] = flags
    return result, rows, C, date_info, warnings_


def per_row_json(r):
    out = {k: v for k, v in r.items() if k != "cue"}
    out["grounding"] = {k: v for k, v in r["grounding"].items() if not isinstance(v, defaultdict)}
    if r["schema"]:
        out["schema"] = {k: (dict(v) if isinstance(v, defaultdict) else v) for k, v in r["schema"].items()}
    return out


# =============================================================================
# 14. Main
# =============================================================================

def from_release(row):
    """A record of the released dataset (data/<split>.jsonl: "ontology" and "entities") in the
    flat form used here; other rows are returned unchanged."""
    if "ontology" not in row:
        return row
    flat = {k: v for k, v in row.items() if k not in ("ontology", "entities")}
    flat.update({k: row["ontology"][k] for k in ("category", "classes", "relations", "hierarchy")})
    flat["entity_links"] = [{"entity_label": e["label"], "URI": e["URI"]} for e in row.get("entities", [])]
    return flat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("what to evaluate (one or both)")
    src.add_argument("--predictions", help="Extraction predictions (JSONL: index, category, prediction, target, finish_reason)")
    src.add_argument("--run_dir", help="Pipeline output: one category folder, or the folder with all category folders. "
                                       "Scores the extraction and, if the run has linking_predictions.jsonl, the linking. "
                                       "Needs --source (prepare_data.py's documents_source.jsonl).")
    src.add_argument("--linking_predictions", help="Linking predictions of the inference client (JSONL, one row per mention)")
    gold = ap.add_argument_group("gold")
    gold.add_argument("--source", help="Gold data: the released data/<split>.jsonl, or a full data file with index, "
                                       "category, input_text, anchors, triplets, classes, relations, hierarchy "
                                       "(dev_full.jsonl, or documents_source.jsonl for pipeline runs). "
                                       "Without it the gold comes from each prediction row's 'target'.")
    gold.add_argument("--linking_gold", help="Linking prompt file of the same split (the release's prompts/linking/<split>.jsonl, "
                                             "= dev_linking_messages.jsonl); "
                                             "not needed if the prediction rows carry correct_answer and candidates")
    gold.add_argument("--hierarchy_xml", default=DEFAULT_HIERARCHY,
                      help="hierarchy.xml for SS and type-error classes (default: hierarchy.xml next to this script); "
                           "'per_record' uses each record's own hierarchy")
    opt = ap.add_argument_group("options")
    opt.add_argument("--output_dir", required=True, help="Where report.txt, scores.json and the error files go")
    opt.add_argument("--normalize_dates", action="store_true",
                     help="ISO-normalize date objects in gold and predictions before scoring ('6 June 1767' = '1767-06-06')")
    opt.add_argument("--examples", type=int, default=5, help="Examples per error category in report.txt (default 5)")
    opt.add_argument("--seed", type=int, default=0, help="Seed for picking the examples (default 0)")
    opt.add_argument("--pred_field", default=None,
                     help=f"Field with the linking answer (default: first of {', '.join(PRED_FIELDS)})")
    opt.add_argument("--domains", help="score only these domains (all sizes: Film = 1_Film, 2_Film, 3_Film): "
                                       "a list separated by ':' or ',', or a preset: " + ", ".join(DOMAIN_PRESETS) +
                                       " (e.g. the out-of-domain side of a held-out experiment)")
    opt.add_argument("--exclude_domains", help="score all but these domains (same forms; the in-domain side)")
    opt.add_argument("--match_by_order", action="store_true",
                     help="Match linking predictions to --linking_gold by row order (only if both are in the same order)")
    a = ap.parse_args()

    if not (a.predictions or a.run_dir or a.linking_predictions):
        ap.error("give --predictions, --run_dir or --linking_predictions")
    if a.predictions and a.run_dir:
        ap.error("--predictions and --run_dir are two sources of extraction predictions: give one")
    if a.run_dir and not a.source:
        ap.error("--run_dir needs --source (data/<split>/documents_source.jsonl from prepare_data.py)")
    if a.run_dir and a.linking_predictions:
        ap.error("--run_dir brings its own linking predictions; leave out --linking_predictions")
    hierarchy_xml = None if a.hierarchy_xml in (None, "", "per_record") else a.hierarchy_xml
    if hierarchy_xml and not os.path.exists(hierarchy_xml):
        raise SystemExit(f"--hierarchy_xml {hierarchy_xml} not found (pass 'per_record' to use each record's hierarchy)")
    os.makedirs(a.output_dir, exist_ok=True)
    out = lambda name: os.path.join(a.output_dir, name)

    keep_d, drop_d = parse_domains(a.domains), parse_domains(a.exclude_domains)
    if keep_d and drop_d:
        ap.error("give --domains or --exclude_domains, not both")
    in_scope = domain_filter(keep_d, drop_d)
    scoped = (lambda rows, key="index": [r for r in rows if in_scope(r.get(key) or r.get("category"))]) \
        if in_scope else (lambda rows, key="index": rows)
    source = [from_release(r) for r in read_jsonl(a.source)] if a.source else None
    if source is not None and in_scope:
        source = scoped(source)
        if not source:
            raise SystemExit(f"no --source rows in the domains {sorted(keep_d or drop_d)}: check the names "
                             f"(e.g. Film, MusicalWork, Scientist) or the preset ({', '.join(DOMAIN_PRESETS)})")
    source_by_index = {r.get("index"): r for r in source} if source else {}
    scores = {"settings": {"predictions": a.predictions, "run_dir": a.run_dir, "source": a.source,
                           "linking_predictions": a.linking_predictions, "linking_gold": a.linking_gold,
                           "hierarchy": hierarchy_xml or "per-record hierarchy",
                           "normalize_dates": a.normalize_dates, "tokenizer": tokenizer_in_use(),
                           "domains": ", ".join(sorted(keep_d)) if keep_d else None,
                           "excluded_domains": ", ".join(sorted(drop_d)) if drop_d else None}}
    R = ["=" * 100, "GO-KGC evaluation", "=" * 100]
    R += [f"{k + ':':21s}{v}" for k, v in scores["settings"].items() if v not in (None, False)]
    R.append("")

    pred_rows, link_rows = None, None
    if a.predictions:
        pred_rows = scoped(read_jsonl(a.predictions))
    if a.run_dir:
        pred_rows, link_rows, run_health = collect_run(a.run_dir, source_by_index)
        if in_scope:
            pred_rows = scoped(pred_rows)
            link_rows = scoped(link_rows, "doc_id") if link_rows is not None else None
            run_health["documents_in_scored_domains"] = len(pred_rows)
        with open(out("collected_predictions.jsonl"), "w", encoding="utf-8") as f:
            for r in pred_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # score only the documents of this run (one category folder -> that category's documents)
        run_ids = {r["index"] for r in pred_rows}
        unknown = sorted(run_ids - set(source_by_index))
        if unknown:
            raise SystemExit(f"{len(unknown)} documents of --run_dir are not in --source, e.g. {unknown[:3]}. "
                             f"Is --source the documents_source.jsonl of the same split?")
        source = [r for r in source if r.get("index") in run_ids]
        scores["pipeline"] = run_health
        R += ["Pipeline run: " + ", ".join(f"{k} {v}" for k, v in sorted(run_health.items())), ""]

    if pred_rows is not None:
        result, rows, C, date_info, warns = evaluate_extraction(pred_rows, source, hierarchy_xml, a.normalize_dates)
        if date_info:
            scores["settings"]["date_normalization"] = date_info
        for w in warns:
            print("WARNING:", w)
        R += [f"WARNING: {w}" for w in warns]
        scores["extraction"] = result
        scores["error_analysis"] = error_summary(C)
        R += ["#" * 100, "PART A. EXTRACTION SCORES", "#" * 100] + render_scores(result, scores["settings"])
        R += ["#" * 100, "PART B. EXTRACTION ERROR ANALYSIS", "#" * 100] + render_errors(C, a.examples, a.seed)
        with open(out("per_row.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(per_row_json(r), ensure_ascii=False, default=dict) + "\n")
        with open(out("errors.jsonl"), "w", encoding="utf-8") as f:
            for e in C.errors:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        with open(out("errors.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["index", "domain", "n_triples", "level", "category", "subcategory", "gold", "prediction",
                        "input_text", "detail"])
            for e in C.errors:
                w.writerow([e["index"], e["domain"], e["n_triples"], e["level"], e["category"], e["subcategory"],
                            e["gold"] or "", e["prediction"] or "", e["input_text"] or "",
                            json.dumps(e["detail"], ensure_ascii=False)])

    lrows, e2e = None, None
    if a.linking_predictions:
        lp = scoped(read_jsonl(a.linking_predictions))
        if not lp:
            raise SystemExit(f"{a.linking_predictions} is empty" + (" in these domains" if in_scope else ""))
        if a.pred_field is None and not any(f in lp[0] for f in PRED_FIELDS):
            raise SystemExit(f"{a.linking_predictions}: no answer field found (looked for {', '.join(PRED_FIELDS)}); "
                             f"pass --pred_field. Fields in the first row: {list(lp[0])}")
        gold_rows = scoped(read_jsonl(a.linking_gold)) if a.linking_gold else None
        lp, lg, how, ambiguous, n_missing = attach_gold(lp, gold_rows, a.linking_predictions, a.pred_field,
                                                        a.match_by_order)
        if ambiguous:
            how += f"; {ambiguous} rows share index and correct answer with another mention"
        if n_missing:
            print(f"WARNING: {n_missing} of {len(lg)} gold mentions have no linking prediction; scored as missing (wrong)")
        metrics, lrows = evaluate_linking(lp, lg, a.pred_field)
    elif link_rows is not None:
        lp, lg, e2e = pipeline_linking(link_rows, {i: source_by_index[i] for i in {r["doc_id"] for r in link_rows}
                                                   if i in source_by_index})
        how = "--source gold entity anchors, matched by span"
        metrics, lrows = evaluate_linking(lp, lg, None)
        metrics["end_to_end"] = e2e
    if lrows is not None:
        scores["linking"] = metrics
        R += ["#" * 100, "PART C. ENTITY LINKING", "#" * 100] + render_linking(metrics, lrows, how, a.examples, e2e)
        with open(out("linking_details.jsonl"), "w", encoding="utf-8") as f:
            for r in lrows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(out("scores.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False, default=dict)
    report = "\n".join(R) + "\n"
    with open(out("report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    files = ["report.txt", "scores.json"]
    if pred_rows is not None:
        files += ["per_row.jsonl", "errors.jsonl", "errors.csv"]
    if lrows is not None:
        files.append("linking_details.jsonl")
    if a.run_dir:
        files.append("collected_predictions.jsonl")
    print(f"Saved in {a.output_dir}: {', '.join(files)}")


if __name__ == "__main__":
    main()