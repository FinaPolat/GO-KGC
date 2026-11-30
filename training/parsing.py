"""
Output parsers for the two tasks.

`parse_grounded_output` parses the extraction output, the {"anchors": [...],
"triplets": [...]} JSON schema. (The legacy pipe-delimited OSKGC parser has been
retired — all data, including what was previously the "OSKGC condition," is now
in this same grounded JSON schema.)

`parse_linking_output` parses the entity-linking output: one Wikipedia page ID
copied from the candidate list, or exactly "None of the candidates" (prompts from
compile_linking_prompts.py). `linking_metrics` scores a set of linking predictions.
"""

import json
import re
from typing import Optional


# ---------------------------------------------------------------------------
# Grounded / typed JSON parser
# ---------------------------------------------------------------------------

_REQUIRED_TRIPLET_KEYS = {
    "subject_grounding", "subject", "subject_type",
    "relation_grounding", "relation",
    "object_grounding", "object", "object_type",
}
_REQUIRED_GROUNDING_KEYS = {"anchor_text", "anchor_type"}
_REQUIRED_STRING_FIELDS = ["subject", "subject_type", "relation", "object", "object_type"]

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", text.strip()).strip()


def _try_parse_json(text: str) -> Optional[dict]:
    cleaned = _strip_code_fences(text)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: the model may have emitted leading/trailing prose around the
    # JSON blob. Try the substring between the first '{' and the last '}'.
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def _is_valid_grounding(g) -> bool:
    return (
        isinstance(g, dict)
        and _REQUIRED_GROUNDING_KEYS.issubset(g.keys())
        and isinstance(g.get("anchor_text"), str)
        and isinstance(g.get("anchor_type"), str)
    )


def _is_valid_triplet(t) -> bool:
    if not isinstance(t, dict) or not _REQUIRED_TRIPLET_KEYS.issubset(t.keys()):
        return False
    if not all(isinstance(t.get(k), str) and t.get(k).strip() for k in _REQUIRED_STRING_FIELDS):
        return False
    return (
        _is_valid_grounding(t.get("subject_grounding"))
        and _is_valid_grounding(t.get("object_grounding"))
        and _is_valid_grounding(t.get("relation_grounding"))
    )


def parse_grounded_output(text: str) -> tuple:
    """
    Parse model output into (anchors, triplets, format_score).

    Returns (None, None, 0.0) on a hard failure (not valid JSON, or not the
    expected top-level shape) — callers should treat that the same way the
    old pipe-parser's (None, 0.0) was treated: zero reward.

    On success, `triplets` contains only the structurally valid triplet
    dicts (all required keys present, groundings well-formed, string fields
    non-empty); `anchors` similarly contains only well-formed anchor dicts.
    `format_score` is the fraction of *emitted* triplets that were
    structurally valid — 1.0 if the model emitted nothing (a legitimately
    empty {"anchors": [], "triplets": []} is not a formatting failure).
    """
    obj = _try_parse_json(text)
    if obj is None:
        return None, None, 0.0

    anchors_raw = obj.get("anchors", [])
    triplets_raw = obj.get("triplets", [])
    if not isinstance(anchors_raw, list) or not isinstance(triplets_raw, list):
        return None, None, 0.0

    valid_triplets = [t for t in triplets_raw if _is_valid_triplet(t)]
    valid_anchors = [a for a in anchors_raw if _is_valid_grounding(a)]

    if not triplets_raw:
        format_score = 1.0
    else:
        format_score = len(valid_triplets) / len(triplets_raw)

    return valid_anchors, valid_triplets, format_score


# ---------------------------------------------------------------------------
# Entity-linking parser
# ---------------------------------------------------------------------------

NONE_ANSWER = "None of the candidates"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ID_RE = re.compile(r"(?<![\w.])\d+(?![\w.]*\d)")           # a standalone run of digits
_NONE_RE = re.compile(r"\bnone\s+of\s+the\s+candidates\b", re.IGNORECASE)
_TRIM = " \t\r\n\"'`.,;:!*"                                      # wrapping a model may add


def parse_linking_output(text: str, candidates=None) -> tuple:
    """
    Parse a linking answer into (prediction, format_score).

    `prediction` is the chosen page ID as a string, NONE_ANSWER, or None if no
    answer could be found. `format_score`:
      1.0  the answer is exactly an ID or exactly "None of the candidates"
           (after removing whitespace, quotes, code fences, a trailing period and an
           empty <think></think> block)
      0.5  one answer was recovered from surrounding text (e.g. "The answer is 28721.");
           a leading "Answer:" alone does not count against the format
      0.0  no answer, several different answers, or an ID that is not among
           `candidates` (when given). The ID is still returned as `prediction` for
           error analysis, but it should count as wrong.

    `candidates`: the shown candidate page IDs (the row's "candidates" field).
    """
    if not isinstance(text, str):
        return None, 0.0
    cleaned = _strip_code_fences(_THINK_RE.sub("", text)).strip(_TRIM)
    if cleaned.lower().startswith("answer"):                 # "Answer: 28721"
        cleaned = cleaned[len("answer"):].strip(_TRIM)
    cand = None if candidates is None else {str(c) for c in candidates}

    def check(pred, score):
        if pred != NONE_ANSWER and cand is not None and pred not in cand:
            return pred, 0.0
        return pred, score

    # strict: exactly one answer
    if cleaned.isdigit():
        return check(cleaned, 1.0)
    if cleaned.lower() == NONE_ANSWER.lower():
        return NONE_ANSWER, 1.0

    # lenient: one answer inside other text
    ids = set(_ID_RE.findall(cleaned))
    has_none = bool(_NONE_RE.search(cleaned))
    if len(ids) == 1 and not has_none:
        return check(ids.pop(), 0.5)
    if has_none and not ids:
        return NONE_ANSWER, 0.5
    return None, 0.0


def linking_correct(prediction, correct_answer) -> float:
    """1.0 if the prediction equals the correct answer (page ID or NONE_ANSWER), else 0.0."""
    return float(prediction is not None and str(prediction) == str(correct_answer))


def linking_metrics(predictions, correct_answers, label_types=None) -> dict:
    """
    Scores parsed linking predictions (from parse_linking_output) against the
    rows' "correct_answer" values.

    Returns accuracy, the rate of unparseable answers, precision/recall/F1 of
    "None of the candidates", and accuracy per label_type (in_candidates,
    nil_entity, gold_not_retrieved) when `label_types` is given.
    """
    n = len(correct_answers)
    correct = [linking_correct(p, g) for p, g in zip(predictions, correct_answers)]
    pred_none = [p == NONE_ANSWER for p in predictions]
    gold_none = [g == NONE_ANSWER for g in correct_answers]
    tp = sum(p and g for p, g in zip(pred_none, gold_none))
    prec = tp / sum(pred_none) if sum(pred_none) else 0.0
    rec = tp / sum(gold_none) if sum(gold_none) else 0.0
    out = {
        "n": n,
        "accuracy": sum(correct) / n if n else 0.0,
        "unparseable": sum(p is None for p in predictions) / n if n else 0.0,
        "none_predicted": sum(pred_none),
        "none_gold": sum(gold_none),
        "none_precision": prec,
        "none_recall": rec,
        "none_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }
    if label_types is not None:
        by = {}
        for c, lt in zip(correct, label_types):
            by.setdefault(lt, []).append(c)
        out["accuracy_by_label_type"] = {lt: sum(v) / len(v) for lt, v in sorted(by.items())}
    return out
