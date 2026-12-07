#!/usr/bin/env python3
# Copyright 2026 University of Amsterdam (UvA)
# SPDX-License-Identifier: Apache-2.0
"""
One-shot TekGen prompts: the setting of Text2KGBench's own baselines (Vicuna-13B,
Alpaca-LoRA-13B), where every test sentence comes with the most similar TekGen training
sentence and its triples.

    # 1. Text2KGBench's own prompts, unchanged (for a base model such as Qwen/Qwen3-8B)
    python benchmarks/text2kgbench/tekgen_oneshot.py t2k \
        --tekgen ../Text2KGBench/data/wikidata_tekgen --out tekgen/prompts_t2k
    # 2. GO-KGC's prompt with the same example added (for GO-KGC)
    python benchmarks/text2kgbench/tekgen_oneshot.py gokgc \
        --tekgen ../Text2KGBench/data/wikidata_tekgen --prompts tekgen/prompts/tekgen_test.jsonl \
        --schemas tekgen/schemas --out tekgen/prompts_gokgc_oneshot

Both write one file, tekgen_test.jsonl, in the inference client's input format (index,
category, messages, completion = the gold triples), so the vLLM client runs it like any other
prompt file.

  t2k    the prompt of Text2KGBench's baselines/prompts/ont_<onto>_prompts.jsonl as the user
         message, nothing added (Text2KGBench sent it the same way, with no system prompt).
         The model answers in Text2KGBench's format, one relation(subject,object) per line:
         convert with tekgen_to_t2k.py --format t2k.
  gokgc  GO-KGC's own prompt for the sentence (from tekgen_prompts.py), with the example of
         Text2KGBench's prompt (the same sentence and triple) added before the input text:
         its sentence, and its triple with the relation under its name in GO-KGC's schema.
         GO-KGC answers in its own format: convert with tekgen_to_t2k.py as usual. GO-KGC was
         trained without examples in its prompt, so this is an extra setting, not GO-KGC's own.
"""
import argparse
import json
import re
import sys
from pathlib import Path

EXAMPLE_RE = re.compile(r"Example Sentence:\s*(.*?)\nExample Output:\s*(.*?)\n\s*\nTest Sentence:", re.S)
EXAMPLE_BLOCK = """Example: a similar sentence with its triplets under this ontology (anchors and types omitted):
Sentence: {sentence}
Triplets: {triplets}

"""


def parse_t2k_line(line):
    """'relation(subject,object)' -> (subject, relation, object) or None. The relation is the
    text before the first '('; the subject and object are split at the first comma not
    followed by a space (Text2KGBench's examples write 'director(Film,Person)'), else at the
    first comma. Markdown escapes ('\\_') are removed."""
    t = line.strip().replace("\\_", "_")
    t = re.sub(r"^(?:[-*•]\s*|\d+[.)]\s*)", "", t).strip().rstrip(".,;")
    m = re.match(r"^([^()]+?)\s*\((.*)\)\s*$", t)
    if not m:
        return None
    rel, inner = m[1].strip(), m[2]
    commas = [i for i, ch in enumerate(inner) if ch == ","]
    if not commas:
        return None
    tight = [i for i in commas if i + 1 < len(inner) and inner[i + 1] != " "]
    k = (tight or commas)[0]
    s, o = inner[:k].strip(), inner[k + 1:].strip()
    return (s, rel, o) if s and o and rel else None


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def t2k_prompts(tekgen):
    """{id: (ontology id, prompt, example sentence, example output)} from baselines/prompts."""
    out = {}
    for f in sorted(Path(tekgen, "baselines", "prompts").glob("ont_*_prompts.jsonl")):
        oid = f.name[: -len("_prompts.jsonl")]
        for r in read_jsonl(f):
            m = EXAMPLE_RE.search(r["prompt"])
            out[r["id"]] = (oid, r["prompt"], m[1].strip() if m else None, m[2].strip() if m else None)
    if not out:
        sys.exit(f"no prompts in {tekgen}/baselines/prompts")
    return out


def gold(tekgen):
    g = {}
    for f in Path(tekgen, "ground_truth").glob("ont_*_ground_truth.jsonl"):
        g.update({r["id"]: r.get("triples", []) for r in read_jsonl(f)})
    return g


def write(rows, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tekgen_test.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts -> {out / 'tekgen_test.jsonl'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["t2k", "gokgc"])
    ap.add_argument("--tekgen", required=True, help="Text2KGBench's data/wikidata_tekgen folder")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--prompts", help="gokgc: GO-KGC's TekGen prompts (tekgen_prompts.py)")
    ap.add_argument("--schemas", help="gokgc: the schemas/ folder of tekgen_prompts.py")
    a = ap.parse_args()

    t2k, g = t2k_prompts(a.tekgen), gold(a.tekgen)
    if a.mode == "t2k":
        write([{"index": i, "category": oid, "messages": [{"role": "user", "content": p}],
                "completion": json.dumps(g.get(i, []), ensure_ascii=False)}
               for i, (oid, p, _, _) in t2k.items()], a.out)
        return

    if not (a.prompts and a.schemas):
        ap.error("gokgc needs --prompts and --schemas")
    label_to_name = {}
    for p in Path(a.schemas).glob("ont_*.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        label_to_name[s["id"]] = {lab.replace(" ", "_"): name for name, lab in s["relation_label"].items()}
    rows, missing, unparsed = [], 0, 0
    for r in read_jsonl(a.prompts):
        oid, _, sent, outline = t2k.get(r["index"], (None, None, None, None))
        if sent is None:
            missing += 1
            rows.append(r)
            continue
        triplets = []
        for line in outline.splitlines():
            t = parse_t2k_line(line)
            if t is None:
                unparsed += 1
                continue
            s, rel, o = t
            triplets.append({"subject": s, "relation": label_to_name.get(oid, {}).get(rel, rel), "object": o})
        block = EXAMPLE_BLOCK.format(sentence=json.dumps(sent, ensure_ascii=False),
                                     triplets=json.dumps(triplets, ensure_ascii=False))
        msgs = [dict(m) for m in r["messages"]]
        user = msgs[-1]["content"]
        k = user.rfind("Input text:")
        if k < 0:
            sys.exit(f"{r['index']}: no 'Input text:' in the GO-KGC prompt")
        msgs[-1]["content"] = user[:k] + block + user[k:]
        rows.append({**r, "messages": msgs})
    write(rows, a.out)
    if missing or unparsed:
        print(f"{missing} sentences without a Text2KGBench example (kept without one); "
              f"{unparsed} example lines not parsed", file=sys.stderr)


if __name__ == "__main__":
    main()
