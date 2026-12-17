# GO-KGC prompts

This page gives condensed versions of the three prompts used in GO-KGC, for reading. The full prompts are built by the scripts named under each heading; those scripts are the source of truth.

- **Extraction** and **entity linking** are the two tasks of the GO-KGC models (paper, Sect. 4). Both prompts are zero-shot.
- **Anchor annotation** is the prompt given to GPT-6-luna to place the anchor spans when building the GO-KGC dataset (paper, Sect. 3).

Both model tasks share a one-sentence system prompt:

```text
You are a knowledge graph construction assistant, expert in ontology-based information extraction, entity and relation recognition, coreference resolution, relation canonicalization, hierarchical type prediction, and entity linking. Use your expertise and follow the user instructions to complete the task and satisfy the output requirements.
```

Variables marked with `$` (model prompts) or `{}` (annotation prompt) are filled in by the scripts.

## 1. Extraction

Full prompt: `go_kgc/prompts.py`

```text
Extract a knowledge graph from the input text according to the provided ontology schema.

## ANCHORS
List every "entity", "relation" and "literal" mention; anchor_text must reproduce the source text exactly. Sweep the whole text first, then extract triplets from that list.

## COREFERENCE
Resolve pronouns, aliases and abbreviations to a clearly supported antecedent; do not create a separate entity for another expression of the same thing.

## RELATIONS
A relation anchor is the exact surface expression of an ontology relation (may be multi-word). Map it to a canonical relation; reverse subject and object if the text expresses the relation in the opposite direction.

## COMPLETENESS
One triplet per stated relation, including coordinated or shared arguments.

## GROUNDING
Ground every subject and object in an anchor. subject/object is the canonical value and may differ from the anchor (capitalization, literal normalization). Anchor type and ontology type are independent.

## TYPES
Use the hierarchy to choose the most specific type the text supports, not a merely plausible subtype.

## VALIDITY
Omit any triplet without grounded elements, a canonical relation and valid types. Extract only what the text explicitly or unambiguously supports.

## OUTPUT
Return ONLY valid JSON:
{"anchors": [{"anchor_text": str, "anchor_type": str}],
 "triplets": [{"subject_grounding": {...}, "subject": str, "subject_type": str,
               "relation_grounding": {...}, "relation": str,
               "object_grounding": {...}, "object": str, "object_type": str}]}

Input text: $text
Ontology schema: $schema_block
Output:
```

## 2. Entity linking

Full prompt: `go_kgc/prompts.py`

```text
Entity linking: decide which Wikipedia entity a marked mention in a text refers to.

## INPUT
The text with the mention marked [[ ... ]]; the mention as written and the entity it refers to (they differ for pronouns); its types (several joined by " / "); candidates with Wikipedia page ID, title and short description.

## DECISION
Use the text, the entity name and the type. Check qualifiers in parentheses, e.g. "Labour Party (Argentina)"; prefer the candidate that fits the role, place, time or domain. If none is the entity, answer "None of the candidates"; never choose a candidate that is only related to it or merely shares its name.

## OUTPUT
Exactly the page ID (digits only) or: None of the candidates. No other text.

Text: $text
Mention as written: $anchor_text   Refers to: $mention   Entity type: $entity_type
Candidates: $candidates
Answer:
```

## 3. Anchor annotation (dataset construction)

Full prompt: `dataset_construction/4_anchors/build_anchor_prompts.py`

```text
Given a sentence, class and relation descriptions, and a JSON skeleton of KG triples, annotate the exact textual spans expressing each triple component. Replace every "annotate_here" value; do NOT change any other value, key or the structure.

## ANCHOR_TEXT
The exact substring of the sentence. Entities: the shortest unambiguous span, without leading articles; it may differ from the KG label ("American" for "United States"). Relations: the minimal predicate phrase, without subject and object words; the sentence order may reverse the triple. Split relations: join the pieces with " ... ". Implicit relations: the minimal cue, e.g. the "(" of a parenthetical, the comma of an apposition, "'s", or a modifier ("Italian" in "the Italian film").

## OCCURRENCE
The 1-based index of the intended case-sensitive, whole-word match ("in" does not occur in "Washington"); for short anchors, the one next to the subject or object it connects; for split relations, the first piece.

## CONSISTENCY
The same mention gets the same anchor_text and occurrence in every triple.

Sentence: {text}
Class and Relation Descriptions: {descriptions}
Triplets Skeleton: {skeleton}

Before responding, verify that no "annotate_here" remains, nothing else changed, every anchor_text appears verbatim and every occurrence is correct.
Return ONLY the completed JSON object.
```
