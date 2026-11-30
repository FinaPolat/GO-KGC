"""Compile anchor annotation prompts (ChatML) from gold triples.

The LLM fills in every "annotate_here" (anchor_text, occurrence) in half-filled
triplets. Anchor types are filled in from the ontology. Run inference separately,
then add spans with add_anchor_spans.py.

    python build_anchor_prompts.py data_dir/ descriptions.json [out_dir/]

Reads every *.jsonl in data_dir and writes all prompts to one file,
out_dir/<data_dir name>_prompts.jsonl (out_dir defaults to the current directory).
Each line: {"index", "source_file", "messages": [system, user]}
descriptions.json: {"classes": {name: text}, "relations": {name: text}}
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the go-kgc repository: go_kgc/
from go_kgc.anchor_checks import literal_expected

BLANK = "annotate_here"

SYSTEM = (
    "You are a meticulous annotator for Knowledge Graph (KG) textual grounding. "
    "Your task is to align existing (subject, relation, object) triples with their "
    "exact textual evidence in a provided sentence. This is a grounding task, "
    "NOT a triple extraction task."
)

USER = """Given a sentence, class and relation descriptions, and a JSON skeleton of KG triples, annotate the exact textual spans expressing each triple component.

Replace every "annotate_here" value in the skeleton. Do NOT change any other value, key or the structure.

### ANNOTATION GUIDELINES

1. **anchor_text (Verbatim Extraction)**

   - Extract the exact substring from the sentence, preserving casing, spelling, and punctuation.
   - **Entities (Subject/Object):** Select the shortest unambiguous span naming the entity or value. Exclude leading articles unless part of an official name. The span may differ from the KG label (e.g., "American" for "United States").
   - Accept aliases and alternative surface forms when the intended entity is unambiguous.
   - **Relations:** Select the minimal predicate phrase expressing the KG relation, including necessary auxiliaries, prepositions, and particles. Exclude subject and object words. The sentence order may be the reverse of the triple direction (e.g., "X is the leader of Y" for (Y, leader, X)).
   - **Split relations:** If the relation is expressed by two non-adjacent pieces, join them with " ... " in sentence order (e.g., "has a ... runway length of").
   - **Implicit relations:** If no words express the relation, annotate the minimal cue in the sentence that signals it: the opening parenthesis of a parenthetical (e.g., "(" in "X (Y)"), the comma of an apposition, the possessive "'s", or the modifier word (e.g., "Italian" in "the Italian film"), even if that word is also part of the subject or object span.

2. **occurrence (1-based Indexing)**

   - Count exact, case-sensitive, WHOLE-WORD occurrences of anchor_text in the sentence, scanning left to right.
   - Never count a match inside a longer word: "in" does not occur in "Washington" or "ingredient", "he" does not occur in "the".
   - A whole-word match inside a longer name does count (e.g., "1856" in "09/22/1856", "Belgium" in "Philippe of Belgium").
   - Assign the 1-based index of the intended occurrence. Short anchors ("in", "of", "1") often occur several times: pick the one next to the subject or object it connects.
   - For a split relation, the occurrence refers to the first piece.

3. **Global Consistency**

   - Identical entity or relation mentions referring to the same textual occurrence MUST receive identical anchor_text and occurrence values across triples.
   - Distinguish different mentions of the same entity using their respective occurrence indices.
   - Use class and relation descriptions and sentence context to resolve ambiguity, without treating descriptions as evidence.

### INPUT DATA

Sentence:
{text}

Class and Relation Descriptions:
{descriptions}

Triplets Skeleton:
{skeleton}

### FINAL VALIDATION

Before responding, verify that:
- No "annotate_here" remains and no value is null.
- The JSON structure and all values other than the replaced "annotate_here" values remain unchanged.
- Every anchor_text appears verbatim in the sentence and all occurrence indices are correct.
- Shared mentions are annotated consistently.

### OUTPUT

Return ONLY the completed JSON object, preserving the exact input structure. Do not wrap it in markdown code fences.
"""


# ---------------------------------------------------------------- build

def skeleton(record):
    rels = {r["name"]: r for r in record["relations"]}
    triplets = []
    for t in record["triples"]:
        # anchor types are fixed by the ontology: subject -> entity, relation -> relation,
        # object -> literal if its type or the relation's range is a datatype (xsd:...)
        rng = rels.get(t["relation"], {}).get("range", [])
        obj_type = "literal" if literal_expected(t, rng) else "entity"
        triplets.append({
            "subject_grounding": {"anchor_text": BLANK, "anchor_type": "entity", "occurrence": BLANK},
            "subject": t["subject"], "subject_type": t["subject_type"],
            "relation_grounding": {"anchor_text": BLANK, "anchor_type": "relation", "occurrence": BLANK},
            "relation": t["relation"],
            "object_grounding": {"anchor_text": BLANK, "anchor_type": obj_type, "occurrence": BLANK},
            "object": t["object"], "object_type": t["object_type"]})
    return {"triplets": triplets}


def lookup(desc, kind, name, missing):
    text = desc.get(kind, {}).get(name)
    if not text:
        missing.add(f"{kind}:{name}")
        return "(no description)"
    return text


def describe(record, desc, missing):
    """One block per triple: its relation, subject type and object type."""
    rels = {r["name"]: r for r in record["relations"]}
    blocks = []
    for i, t in enumerate(record["triples"], 1):
        d = rels.get(t["relation"], {"domain": ["?"], "range": ["?"]})
        blocks.append(
            f"Triplet {i}: ({t['subject']}, {t['relation']}, {t['object']})\n"
            f"- relation {t['relation']}: {lookup(desc, 'relations', t['relation'], missing)} "
            f"Domain: {', '.join(d['domain'])}. Range: {', '.join(d['range'])}.\n"
            f"- subject type {t['subject_type']}: {lookup(desc, 'classes', t['subject_type'], missing)}\n"
            f"- object type {t['object_type']}: {lookup(desc, 'classes', t['object_type'], missing)}")
    return "\n\n".join(blocks)


def build(record, desc, missing):
    user = USER.format(text=record["input_text"], descriptions=describe(record, desc, missing),
                       skeleton=json.dumps(skeleton(record), indent=2, ensure_ascii=False))
    return {"index": record["index"],
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def jsonl_files(folder):
    files = sorted(Path(folder).glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {folder}")
    return files


if __name__ == "__main__":
    data_dir, desc_path = sys.argv[1:3]
    folder = Path(data_dir).resolve()
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{folder.name}_prompts.jsonl"
    with open(desc_path) as f:
        desc = json.load(f)
    missing, seen, total = set(), set(), 0
    with open(out_path, "w") as out:
        for path in jsonl_files(folder):
            records = read_jsonl(path)
            for r in records:
                if r["index"] in seen:
                    raise SystemExit(f"duplicate index {r['index']!r} in {path.name}")
                seen.add(r["index"])
                prompt = build(r, desc, missing)
                prompt = {"index": prompt["index"], "source_file": path.name,
                          "messages": prompt["messages"]}
                out.write(json.dumps(prompt, ensure_ascii=False) + "\n")
            total += len(records)
            print(f"{path.name}: {len(records)} prompts")
    print(f"total: {total} prompts -> {out_path}")
    if missing:
        print(f"WARNING: {len(missing)} descriptions missing: {sorted(missing)}")