"""Span search and record-level checks shared by add_anchor_spans.py and
finalize_annotations.py.

Occurrences are counted on WHOLE WORDS only: "in" never matches inside
"Washington" or "ingredient", "he" never inside "the". A match may sit inside
a longer name when it is a whole word there ("1856" in "09/22/1856").
"""


def _cuts_word(text, s, e):
    """True when [s, e) starts or ends in the middle of a word."""
    return ((s > 0 and text[s - 1].isalnum() and text[s].isalnum())
            or (e < len(text) and text[e - 1].isalnum() and text[e].isalnum()))


def occurrences(text, s):
    """All whole-word occurrences of s in text, left to right."""
    out, i = [], text.find(s) if s else -1
    while i != -1:
        if not _cuts_word(text, i, i + len(s)):
            out.append([i, i + len(s)])
        i = text.find(s, i + 1)
    return out


def find(text, s, occurrence=1, start=0):
    """Span of the n-th whole-word occurrence of s at or after `start`, or None."""
    occ = [o for o in occurrences(text, s) if o[0] >= start]
    n = occurrence if isinstance(occurrence, int) and occurrence > 0 else 1
    return occ[n - 1] if n <= len(occ) else None


def to_spans(text, g):
    """Grounding -> list of spans. Split relations ("a ... b") give several spans;
    each later piece is searched after the previous one. A piece not found -> None."""
    if not g.get("anchor_text"):
        return []
    pieces = g["anchor_text"].split(" ... ")
    spans = [find(text, pieces[0], g.get("occurrence", 1))]
    for p in pieces[1:]:
        spans.append(find(text, p, 1, spans[-1][1]) if spans[-1] else None)
    return spans


def relation_cue(text, rel_spans, ent_spans):
    """'structural' for punctuation, a possessive or a word shared with the
    subject/object (implicit relation), otherwise 'lexical'."""
    if not rel_spans:
        return None
    words = " ... ".join(text[s:e] for s, e in rel_spans)
    structural = (not any(c.isalnum() for c in words)
                  or words.strip() in ("'s", "’s")
                  or any(s1 < e2 and s2 < e1 for s1, e1 in rel_spans for s2, e2 in ent_spans))
    return "structural" if structural else "lexical"


def literal_expected(triple, relation_range=None):
    """The object is a literal when its type or the relation's range is a datatype."""
    if str(triple.get("object_type", "")).startswith("xsd:"):
        return True
    return bool(relation_range) and all(str(x).startswith("xsd:") for x in relation_range)


def record_problems(text, triplets):
    """Problems that point to a wrong span. Triplets must carry 'span' on every grounding."""
    problems = []
    ents = set()
    for i, t in enumerate(triplets):
        for role in ("subject", "relation", "object"):
            for s, e in t[f"{role}_grounding"].get("span") or []:
                if _cuts_word(text, s, e):
                    problems.append(f"t{i}: {role} cuts a word: {text[s:e]!r} at {s}")
        subj = t["subject_grounding"].get("span") or []
        obj = t["object_grounding"].get("span") or []
        if subj:
            ents.add(tuple(subj[0]))
        if obj:
            ents.add(tuple(obj[0]))
        # same span for subject and object although the words occur again
        if subj and subj == obj and len(occurrences(text, text[subj[0][0]:subj[0][1]])) > 1:
            problems.append(f"t{i}: subject and object share a span: {text[subj[0][0]:subj[0][1]]!r}")

    # an entity inside another one is a wrong occurrence when the same words
    # also occur outside every other entity ("1" in "ALV X-1" vs "had 1 launch")
    for a in ents:
        for b in ents:
            if a != b and b[0] <= a[0] and a[1] <= b[1]:
                words = text[a[0]:a[1]]
                free = [o for o in occurrences(text, words)
                        if not any(tuple(o) != c and c[0] <= o[0] and o[1] <= c[1] for c in ents)]
                if free:
                    problems.append(f"{words!r} lies inside {text[b[0]:b[1]]!r} "
                                    f"but also occurs on its own at {free[0][0]}")
    return problems
