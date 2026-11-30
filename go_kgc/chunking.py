"""Split a document into overlapping sentence windows, map the model's anchors
back to document offsets, and merge the triplets of all windows.

    chunker = Chunker(window=2, stride=1)
    chunks = chunker.chunks(document)
    results = [(c, ground_triplets(c, model_output_for(c.text))) for c in chunks]
    triplets, issues = merge_triplets(results)

Spans are resolved with anchor_checks.to_spans, the rule used for the gold data:
the model's `occurrence` counts whole-word matches inside the chunk text, and
the resulting span is shifted by the chunk's start offset.
"""
import bisect
import copy
import itertools
import re
from dataclasses import dataclass

from nltk.tokenize import PunktTokenizer

from .anchor_checks import find, occurrences, to_spans

# Abbreviations (lowercase, without the period) after which a sentence never ends.
ABBREVIATIONS = {
    "st", "mt", "ft", "mr", "mrs", "ms", "dr", "prof", "jr", "sr", "rev", "gen",
    "gov", "sen", "rep", "col", "lt", "sgt", "capt", "no", "nos", "vol", "vs",
    "etc", "inc", "ltd", "co", "corp", "dept", "univ", "ave", "approx", "est",
}

_LAST_WORD = re.compile(r"(?<![A-Za-z])([A-Za-z]+)\.[\"'”’)\]]*$")
_ORDINAL = re.compile(r"(?:^|\s)\d{1,2}\.$")          # a bare 1- or 2-digit number ...
_CLUB = re.compile(r"[A-Z]{2,4}\b")                  # ... before a club acronym: "1. FC Köln"
_ABBR_COMMA = re.compile(r"\S+\.,")                   # a first word ending in ".,"


@dataclass(frozen=True)
class Chunk:
    id: int
    start: int          # offset of the chunk in the document
    end: int
    text: str           # == document[start:end]
    sentences: tuple    # indices of the sentences in this chunk
    sentence_spans: tuple = ()   # their (start, end) in the document


class Chunker:
    """Sentence windows of `window` sentences, moving `stride` sentences at a time.

    With window=2, stride=1 every sentence is seen twice, once with the sentence
    before it, which gives pronouns their antecedent.
    """

    def __init__(self, window=2, stride=1, abbreviations=(), language="english",
                 max_sentence_chars=1000):
        if window < 1 or not 1 <= stride <= window:
            raise ValueError("need window >= 1 and 1 <= stride <= window")
        self.window, self.stride = window, stride
        self.max_sentence_chars = max_sentence_chars   # a repair never grows a sentence past this
        self.abbreviations = ABBREVIATIONS | {a.lower().rstrip(".") for a in abbreviations}
        self._punkt = PunktTokenizer(language)

    # sentences ---------------------------------------------------------------

    def _no_break_after(self, left, right):
        """True when Punkt's break between `left` and `right` is wrong."""
        m = _LAST_WORD.search(left)
        if m:
            word = m.group(1)
            if len(word) == 1 and word.isupper():       # initial or acronym: B., C.D., A.F.C.
                return True
            if word.lower() in self.abbreviations:      # St., Dr., Univ.
                return True
        if _ORDINAL.search(left) and _CLUB.match(right):  # "1. FC Köln", not "Apollo 14. Elliot"
            return True
        if right[:1].islower():                         # next piece starts lowercase
            return True
        if _ABBR_COMMA.match(right):                    # "Acta Palaeontol. | Pol., is ..."
            return True
        if len(right.split()) == 1:                     # a lone token: "Syst.", "FAS."
            return True
        if left.count('"') % 2 == 1:                    # inside double quotes
            return True
        return False

    def sentences(self, text):
        """Sentence spans [(start, end), ...]. Punkt, then wrong breaks merged back.
        Merging errs on the safe side: a merged sentence only makes a chunk longer,
        while a wrong break cuts a name in two."""
        spans = []
        for s, e in self._punkt.span_tokenize(text):
            if (spans and e - spans[-1][0] <= self.max_sentence_chars
                    and self._no_break_after(text[spans[-1][0]:spans[-1][1]], text[s:e])):
                spans[-1] = (spans[-1][0], e)
            else:
                spans.append((s, e))
        return spans

    # chunks ------------------------------------------------------------------

    def chunks(self, text):
        sents = self.sentences(text)
        if not sents:
            return []
        n, starts = len(sents), list(range(0, max(1, len(sents) - self.window + 1), self.stride))
        if starts[-1] + self.window < n:                # make sure the last sentence is covered
            starts.append(n - self.window)
        out = []
        for cid, i in enumerate(starts):
            idx = tuple(range(i, min(i + self.window, n)))
            s, e = sents[idx[0]][0], sents[idx[-1]][1]
            out.append(Chunk(cid, s, e, text[s:e], idx, tuple(sents[j] for j in idx)))
        return out


# spans -----------------------------------------------------------------------

ROLES = ("subject", "relation", "object")


def _inside(a, b):
    return a != b and b[0] <= a[0] and a[1] <= b[1]


MAX_CANDIDATES = 8          # occurrences tried per anchor


def _candidates(text, g):
    """Every span list the grounding could have. With an explicit `occurrence`, only
    that one. Otherwise one per whole-word occurrence of the (first) piece; the later
    pieces of a split relation are searched after the previous piece, as in to_spans.
    [] = not found; [[]] = no anchor text."""
    if not g.get("anchor_text"):
        return [[]]
    if "occurrence" in g:
        spans = to_spans(text, g)
        return [] if None in spans else [spans]
    pieces = g["anchor_text"].split(" ... ")
    out = []
    for o in occurrences(text, pieces[0])[:MAX_CANDIDATES]:
        spans = [o]
        for piece in pieces[1:]:
            nxt = find(text, piece, 1, spans[-1][1])
            if nxt is None:
                break
            spans.append(nxt)
        else:
            out.append(spans)
    return out


def _choose(cands, blockers=(), sentence_of=lambda offset: 0):
    """Pick one candidate per role (subject, relation, object), in this order of priority:
    1. fewest violations of the anchor_checks rules: an anchor inside the subject's or
       object's span, or inside a `blockers` span (subjects and objects of the other
       triplets); subject and object sharing a span;
    2. a relation in a sentence that contains its subject or object, so in a window
       a short relation word ("in", "is") is not taken from the previous sentence;
    3. the earliest occurrences, which is the plain first match when nothing else decides.

    Tested against the gold anchors of dev with gold triplets as predictions. Two
    alternatives to 2. were worse: the anchors closest together (79 wrong spans on
    the original texts instead of 3), and all anchors in one sentence (39): the gold
    puts a subject at its first mention, even when the fact is in a later sentence."""
    best = None
    for combo in itertools.product(*(cands[r] for r in ROLES)):
        sp = dict(zip(ROLES, combo))
        flat = [x for v in combo for x in v]
        subj, obj = sp["subject"], sp["object"]
        ents = [tuple(v[0]) for v in (subj, obj) if len(v) == 1] + list(blockers)
        bad = int(bool(subj) and subj == obj)
        bad += sum(len(sp[r]) == 1 and any(_inside(tuple(sp[r][0]), e) for e in ents) for r in ROLES)
        rel_away = 0                                 # relation outside its entities' sentences
        if sp["relation"] and (subj or obj):
            ent_sents = {sentence_of(v[0][0]) for v in (subj, obj) if v}
            rel_away = int(sentence_of(sp["relation"][0][0]) not in ent_sents)
        key = (bad, rel_away, [s for s, _ in flat])
        if best is None or key < best[0]:
            best = (key, sp)
    return best[1]


_SPLITTER = None


def _sentence_lookup(chunk):
    """offset in the chunk text -> sentence number. Uses the chunk's own sentence
    spans when it has them, else splits the chunk text (same rules)."""
    global _SPLITTER
    spans = [(s - chunk.start, e - chunk.start) for s, e in chunk.sentence_spans]
    if not spans:
        _SPLITTER = _SPLITTER or Chunker()
        spans = _SPLITTER.sentences(chunk.text)
    starts = [s for s, _ in spans]
    return lambda offset: bisect.bisect_right(starts, offset) - 1


def ground_triplets(chunk, triplets):
    """Copy of the chunk's predicted triplets with a document-level `span` on every
    grounding. A grounding whose anchor is not in the chunk gets span [] and an issue.

    The model gives anchor words, usually without an `occurrence`. When the words
    occur more than once, the occurrence is chosen by _choose: first per triplet,
    then again with the subjects and objects of the other triplets as blockers, so
    "Atlantic City" is not placed inside another triplet's "Atlantic City
    International Airport"."""
    out, issues = copy.deepcopy(triplets), []
    cands = []
    for i, t in enumerate(out):
        c = {}
        for role in ROLES:
            g = t.get(f"{role}_grounding") or {}
            t[f"{role}_grounding"] = g
            c[role] = _candidates(chunk.text, g)
            if not c[role]:
                issues.append(f"chunk {chunk.id} t{i}: {role} not found: {g.get('anchor_text')!r}")
                c[role] = [[]]
        cands.append(c)
    sentence_of = _sentence_lookup(chunk)
    chosen = [_choose(c, (), sentence_of) for c in cands]
    for i, c in enumerate(cands):                    # second pass: other triplets block
        blockers = {tuple(v[0]) for j, sp in enumerate(chosen) if j != i
                    for r in ("subject", "object") for v in [sp[r]] if len(v) == 1}
        chosen[i] = _choose(c, blockers, sentence_of)
    for t, sp in zip(out, chosen):                   # chunk offsets -> document offsets
        for role in ROLES:
            t[f"{role}_grounding"]["span"] = [[s + chunk.start, e + chunk.start] for s, e in sp[role]]
    return out, issues


# merging ---------------------------------------------------------------------

def _norm(value):
    return " ".join(str(value).split()).casefold()


def triple_key(t):
    return (_norm(t.get("subject", "")), t.get("relation", ""), _norm(t.get("object", "")))


def _sentence_span(chunk, spans):
    """([start, end], n): the window's sentences that contain the triplet's anchors (the text
    the triplet was read from) and how many they are; the whole window if no anchor has a span."""
    anchor = [s for role in ROLES for s in spans[role] or []]
    sents = [s for s in chunk.sentence_spans if any(a < s[1] and s[0] < b for a, b in anchor)]
    if not sents:
        return [chunk.start, chunk.end], len(chunk.sentence_spans) or None
    return [min(s[0] for s in sents), max(s[1] for s in sents)], len(sents)


def merge_triplets(results):
    """Merge [(chunk, grounded_triplets), ...] into one list.

    One triplet per (subject, relation, object), compared case-insensitively. The
    first prediction's fields are kept; every distinct set of spans it was found
    at goes into `mentions`, so a fact stated twice keeps both groundings. Each mention also
    gives its window (`window_span`) and the window's sentences that contain its anchors
    (`sentence_span`), as document offsets. A later window that types the same triple
    differently is reported, not applied."""
    merged, issues = {}, []
    for chunk, triplets in results:
        for t in triplets:
            key = triple_key(t)
            spans = {role: t[f"{role}_grounding"].get("span", []) for role in ROLES}
            mention = {"chunk": chunk.id, **{f"{r}_span": spans[r] for r in ROLES},
                       "window_span": [chunk.start, chunk.end]}
            mention["sentence_span"], mention["sentences"] = _sentence_span(chunk, spans)
            if key not in merged:
                merged[key] = {**copy.deepcopy(t), "mentions": [mention]}
                continue
            m = merged[key]
            same_spans = lambda x: all(x[f"{r}_span"] == mention[f"{r}_span"] for r in ROLES)
            if not any(same_spans(x) for x in m["mentions"]):   # overlapping windows repeat spans
                m["mentions"].append(mention)
            for side in ("subject_type", "object_type"):
                if t.get(side) != m.get(side):
                    issues.append(f"chunk {chunk.id}: {key} {side} {t.get(side)!r} "
                                  f"differs from {m.get(side)!r}; kept the first")
    return list(merged.values()), issues
