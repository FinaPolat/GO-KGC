"""The extraction and entity-linking prompts, exactly as used for training.

Copied verbatim from compile_extraction_prompts_detailed_schema.py and
compile_linking_prompts.py; tests/test_prompts.py checks that both give
byte-identical prompts. Change the prompts here and in the compile scripts
together (or make the compile scripts import this module), and retrain.

    from go_kgc.prompts import extraction_messages, linking_messages, entity_mentions

The schema verbalizer is the one from the extraction folder: put
schema_verbalizer.py next to this file (it is needed for extraction prompts only).
"""
import collections
import json
import re
from string import Template

NONE_ANSWER = "None of the candidates"
MARK_OPEN, MARK_CLOSE = "[[", "]]"
TYPE_SEP = " / "          # separates several types of one mention

SYSTEM_PROMPT = """You are a knowledge graph construction assistant, expert in ontology-based information extraction, entity and relation recognition, coreference resolution, relation canonicalization, hierarchical type prediction, and entity linking. Use your expertise and follow the user instructions to complete the task and satisfy the output requirements."""

# ---------------------------------------------------------------- extraction

EXTRACTION_TEMPLATE = Template("""Extract a knowledge graph from the input text according to the provided ontology schema.

## ANCHORS
Identify textual anchors: "entity" (a mention of an entity), "relation" (a phrase explicitly expressing a relation), "literal" (a date, number, or other literal value). `anchor_text` must exactly reproduce the source surface text — never a canonical name, normalization, or synonym. Anchors may overlap and repeat. `anchor_type` can be "entity", "relation", or "literal". Before extracting triples, first sweep the entire text independently and list every entity, relation, and literal mention you can find — including ones that may end up in a final triple — then extract triples from that list.

## COREFERENCE
Resolve pronouns, aliases, and abbreviations to their antecedent when constructing a triplet, only when the antecedent is clearly supported by the text. Do not create a separate entity for a different referring expression to the same thing.

## RELATIONS
A relation anchor is the exact surface expression (verbal, nominal, adjectival, or prepositional) that explicitly encodes an ontology relation; it may be multi-word. Map it to a canonical relation from the ontology schema — the canonical relation need not appear verbatim in the text, and must not replace the surface text in `relation_grounding`. Canonical direction is fixed by the ontology: reverse subject and object if the grammatical construction expresses the relation in the opposite direction.

## COMPLETENESS
Produce a separate triplet for each explicitly stated relation, including coordinated or shared arguments, when supported by the schema.

## GROUNDING
Every subject and object must be grounded to an anchor. `anchor_text` is the exact surface expression; `subject`/`object` is the canonical value used in the graph, and may differ from the grounding (e.g. capitalization, literal normalization). Grounded subject and object must be valid ontology types, and the relation must be a canonical relation from the ontology. Anchor type and subject/object type are independent, do NOT conflate them.

## TYPES
Map every subject and object to a valid type from the ontology schema, using the hierarchy to select the most specific type the text supports. Do not assign a subtype merely because it is plausible. `subject_type` and `object_type` must always be a specific type from the ontology hierarchy — never the literal words "entity", "relation", or "literal", which apply only to `anchor_type`.

## VALIDITY
Every triplet needs a grounded subject, relation, and object; a canonical relation from the ontology; and valid ontology types for subject and object. Omit the triplet if any requirement is not met. Extract only what the text explicitly or unambiguously supports.

## OUTPUT
Return ONLY valid JSON, exactly this structure:

{
    "anchors": [
        {"anchor_text": str, "anchor_type": str}
    ],
    "triplets": [
        {
            "subject_grounding": {"anchor_text": str, "anchor_type": str},
            "subject": str,
            "subject_type": str,
            "relation_grounding": {"anchor_text": str, "anchor_type": str},
            "relation": str,
            "object_grounding": {"anchor_text": str, "anchor_type": str},
            "object": str,
            "object_type": str
        }
    ]
}

If no valid triplets exist, return: {"anchors": [], "triplets": []}

Input text:
$text

Ontology schema:
$schema_block

Output:""")


def extraction_messages(text, schema, style="grouped", schema_block=None):
    """Chat messages for extracting from `text` with `schema` = {"classes",
    "relations", "hierarchy"}. `style` must be the --schema-style the model was
    trained with: "grouped" for the final GO-KGC models. Pass `schema_block` to
    reuse a verbalized schema (it is the same for every chunk of a document)."""
    if schema_block is None:
        from .schema_verbalizer import verbalize_schema
        schema_block = verbalize_schema(schema, style=style)
    user = EXTRACTION_TEMPLATE.substitute(text=json.dumps(text, ensure_ascii=False),
                                          schema_block=schema_block)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- linking

LINKING_TEMPLATE = Template("""Entity linking: decide which Wikipedia entity a marked mention in a text refers to.

## INPUT
1. A text in which the mention is marked as [[ ... ]].
2. The mention as written in the text, and the name of the entity it refers to. These differ when the mention is a pronoun or another indirect reference (e.g. "it").
3. The entity type of the mention. If the entity plays several roles in the text, all its types are given, separated by " / " (e.g. "SoccerManager / SoccerPlayer"); they all describe the same entity.
4. A list of candidate Wikipedia entities. Each candidate has a Wikipedia page ID, a title and a short description.

## DECISION
- Use the surrounding text, the entity name and the type to decide.
- Titles with a qualifier in parentheses, e.g. "Labour Party (Argentina)", name one specific entity: check that the qualifier fits the text.
- Prefer the candidate whose description matches the role, place, time or domain implied by the text.
- If one of the candidates is the entity the mention refers to, choose it.
- If none of the candidates is that entity, answer "None of the candidates". Do not choose a candidate that is only related to the entity, or that merely shares its name.

## OUTPUT
Answer with exactly one of:
- the Wikipedia page ID of the chosen candidate, copied exactly from the list (digits only), or
- exactly: None of the candidates
No explanation, no other text.

Text:
$text

Mention as written: $anchor_text
Refers to: $mention
Entity type: $entity_type

Candidates:
$candidates

Answer:""")


def mark_mention(text, span):
    """Insert [[ ]] around every (start, end) pair of the span, right to left."""
    pairs = sorted((tuple(p) for p in span or []), reverse=True)
    for s, e in pairs:
        text = f"{text[:s]}{MARK_OPEN}{text[s:e]}{MARK_CLOSE}{text[e:]}"
    return text


_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def short_description(desc, max_chars=300):
    """Short description + the first sentence(s) of the intro, cut at max_chars."""
    short = (desc.get("short_description") or "").strip()
    summary = " ".join((desc.get("wikipedia_summary") or "").split())
    text = ""
    for sent in _SENT_END.split(summary):
        if not sent:
            continue
        if text and len(text) + 1 + len(sent) > max_chars:
            break
        text = f"{text} {sent}".strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "…"
    if short and text:
        return f"{short}. {text}" if not short.endswith(".") else f"{short} {text}"
    return short or text


def format_candidates(cands, descs, max_chars=300):
    lines = []
    for pid in cands:
        d = descs.get(pid) or {}
        title = d.get("wikipedia_title") or "(unknown title)"
        text = short_description(d, max_chars)
        lines.append(f"ID: {pid} | {title}" + (f" | {text}" if text else ""))
    return "\n".join(lines) if lines else "(no candidates)"


def select_candidates(candidates, candidate_qids, descs, top_k=10, keep_disambiguation=False):
    """Ranked candidates without disambiguation pages (unless kept), cut to top_k.
    Returns (page IDs as strings, Wikidata IDs)."""
    out_p, out_q = [], []
    qids = candidate_qids or [None] * len(candidates)
    for pid, qid in zip(candidates, qids):
        d = descs.get(str(pid))
        if d is None:
            continue                       # page no longer exists
        if d.get("disambiguation") and not keep_disambiguation:
            continue
        out_p.append(str(pid))
        out_q.append(qid or d.get("wikidata_id"))
        if len(out_p) == top_k:
            break
    return out_p, out_q


def linking_messages(text, span, anchor_text, mention, entity_type, candidates_block):
    """Chat messages for linking the mention at `span` (list of [start, end]) in `text`."""
    user = LINKING_TEMPLATE.substitute(text=mark_mention(text, span), anchor_text=anchor_text,
                                       mention=mention, entity_type=entity_type,
                                       candidates=candidates_block)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def mention_id(index, span):
    return f"{index}@{'_'.join(f'{s}-{e}' for s, e in span)}"


# ---------------------------------------------------------------- predictions -> mentions

def entity_mentions(triplets):
    """One linking mention per distinct entity anchor span of grounded triplets
    (from chunking.ground_triplets or merge_triplets), in text order:
    {"span", "anchor_text", "mention", "entity_type"}.

    As for the gold mentions (map_dbpedia_to_wikipedia.build_mentions): `mention` is
    the canonical subject/object name the anchor was resolved to (the last one, if
    triplets disagree), and `entity_type`
    joins all types of the anchor in order of first appearance with " / ", as the
    compile script's DataStore does. Literal anchors and anchors without a span are
    left out. For merged triplets, every mention in `mentions` counts."""
    names, types, anchor = {}, collections.defaultdict(list), {}
    for t in triplets:
        for side in ("subject", "object"):
            g = t.get(f"{side}_grounding") or {}
            if g.get("anchor_type") != "entity":
                continue
            spans = [m[f"{side}_span"] for m in t["mentions"]] if "mentions" in t else [g.get("span")]
            for span in spans:
                if not span:
                    continue
                key = json.dumps(span)
                anchor.setdefault(key, (span, g.get("anchor_text")))
                names[key] = t.get(side)
                if t.get(f"{side}_type"):
                    types[key].append(t[f"{side}_type"])
    out = []
    for key, (span, text) in anchor.items():
        out.append({"span": span, "anchor_text": text, "mention": names[key] or text,
                    "entity_type": TYPE_SEP.join(dict.fromkeys(types[key])) or "unknown"})
    return sorted(out, key=lambda m: m["span"][0][0])
