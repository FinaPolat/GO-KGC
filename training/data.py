"""
Dataset loaders for the two tasks, plus the SFT loader.

Extraction — two files per split from compile_extraction_prompts_detailed_schema.py:

- the full file (e.g. dev_full.jsonl): index, category, input_text, classes,
  relations (dicts with name/domain/range), hierarchy ([child, parent] pairs),
  entity_links, anchors, triplets, messages, completion
- the messages file (e.g. dev_messages.jsonl): index, category, messages, completion

`load_sft_dataset` works with either file. `load_grounded_dataset` needs the full
file (it reads the gold triplets/anchors and the schema). Older files with
`entity_types` and a flat list of relation names are still accepted.

Entity linking — one file per split from compile_linking_prompts.py
(e.g. dev_linking_messages.jsonl): index, mention_id, messages, completion,
correct_answer, label_type, gold_pageid, gold_wikidata_id, candidates,
candidate_qids. It serves both as training file and for the generation sanity
check (`load_linking_dataset`).

`detect_task` tells the file types apart. `load_sft_dataset` accepts several files
at once, e.g. extraction + linking for training one model on both tasks.

(The legacy pipe-format loader has been retired — all data is now in this
enriched format, so there's no second loader/prompt-builder to maintain.)
"""

import json

from datasets import Dataset


def _maybe_json_loads(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    return value


def _read_jsonl(path: str) -> list:
    samples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def _log_prompt_lengths(jsonl_path: str, prompts: list, tokenizer, warn_over: int = 3840):
    lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    print(
        f"  [{jsonl_path}] prompt token lengths — "
        f"min: {min(lengths)}, max: {max(lengths)}, mean: {sum(lengths) / len(lengths):.0f}"
    )
    over_limit = sum(1 for l in lengths if l > warn_over)
    if over_limit:
        print(f"  WARNING: {over_limit}/{len(prompts)} prompts exceed {warn_over} tokens and may be truncated.")


GROUNDED_REQUIRED_KEYS = ("category", "input_text", "messages", "triplets", "anchors")
LINKING_REQUIRED_KEYS = ("messages", "completion", "correct_answer", "candidates")


def detect_task(sample: dict) -> str:
    """'linking' for rows from compile_linking_prompts.py, else 'extraction'."""
    return "linking" if "candidates" in sample and "mention_id" in sample else "extraction"


def _category_from_index(index) -> str | None:
    """'1_Airport_dev_3' -> '1_Airport' (linking rows carry no category field)."""
    if not isinstance(index, str):
        return None
    parts = index.rsplit("_", 2)
    return parts[0] if len(parts) == 3 and parts[2].isdigit() else None


def _is_literal_type(t: str) -> bool:
    return isinstance(t, str) and (t.startswith("xsd:") or t.startswith("rdf:"))


def _schema_sets(s: dict) -> dict:
    """Valid type and relation names for one sample.

    New format: `classes` (list of names) and `relations` as
    {"name", "domain": [...], "range": [...]} dicts. Literal types such as
    `xsd:decimal` are not in `classes` but are valid object types (they appear in
    relation ranges and in the gold triplets), so they are added to valid_types.
    Old format: `entity_types` and a flat list of relation names.
    """
    classes = _maybe_json_loads(s.get("classes", s.get("entity_types"))) or []
    relations = _maybe_json_loads(s.get("relations")) or []

    valid_types = set(classes)
    valid_relations = set()
    for r in relations:
        if isinstance(r, dict):
            valid_relations.add(r["name"])
            for t in list(r.get("domain") or []) + list(r.get("range") or []):
                if _is_literal_type(t):
                    valid_types.add(t)
        else:
            valid_relations.add(r)
    return {"valid_types": valid_types, "valid_relations": valid_relations}


def load_grounded_dataset(jsonl_path: str, tokenizer) -> tuple[Dataset, dict]:
    samples = _read_jsonl(jsonl_path)

    if samples:
        keys = set(samples[0])
        missing = [k for k in GROUNDED_REQUIRED_KEYS + ("relations",) if k not in keys]
        if not {"classes", "entity_types"} & keys:
            missing.append("classes")
        if missing:
            raise ValueError(
                f"{jsonl_path} lacks fields needed by load_grounded_dataset: {missing}. "
                f"Use the full data file (e.g. dev_full.jsonl), not the messages file."
            )

    category_data = {}
    for s in samples:
        cat = s["category"]
        if cat in category_data:
            continue
        category_data[cat] = _schema_sets(s)

    rows = []
    for s in samples:
        prompt = tokenizer.apply_chat_template(
            s["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        triplets = _maybe_json_loads(s["triplets"])
        anchors = _maybe_json_loads(s["anchors"])
        rows.append({
            "prompt": prompt,
            "category": s["category"],
            "input_text": s["input_text"],
            "triplets_json": json.dumps(triplets, ensure_ascii=False),
            "anchors_json": json.dumps(anchors, ensure_ascii=False),
        })

    _log_prompt_lengths(jsonl_path, [r["prompt"] for r in rows], tokenizer)
    return Dataset.from_list(rows), category_data


def load_linking_dataset(jsonl_path: str, tokenizer) -> Dataset:
    """Linking file -> rows with the rendered prompt and what is needed to score a
    generation: correct_answer, candidates (as JSON), label_type, mention_id."""
    samples = _read_jsonl(jsonl_path)
    if samples:
        missing = [k for k in LINKING_REQUIRED_KEYS if k not in samples[0]]
        if missing:
            raise ValueError(
                f"{jsonl_path} lacks fields needed by load_linking_dataset: {missing}. "
                f"Use a linking file from compile_linking_prompts.py."
            )
    rows = []
    for s in samples:
        prompt = tokenizer.apply_chat_template(
            s["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        rows.append({
            "prompt": prompt,
            "mention_id": s.get("mention_id"),
            "category": s.get("category") or _category_from_index(s.get("index")),
            "correct_answer": s["correct_answer"],
            "candidates_json": json.dumps([str(c) for c in s["candidates"]]),
            "label_type": s.get("label_type"),
        })
    _log_prompt_lengths(jsonl_path, [r["prompt"] for r in rows], tokenizer)
    return Dataset.from_list(rows)


def load_sanity_dataset(jsonl_path: str, tokenizer) -> tuple[Dataset, str]:
    """(dataset, task) for the generation sanity check: the full extraction file via
    load_grounded_dataset, or a linking file via load_linking_dataset."""
    first = _read_jsonl(jsonl_path)[:1]
    task = detect_task(first[0]) if first else "extraction"
    if task == "linking":
        return load_linking_dataset(jsonl_path, tokenizer), task
    dataset, _ = load_grounded_dataset(jsonl_path, tokenizer)
    return dataset, task


def _strip_keys_recursive(obj, keys_to_strip: set):
    """Returns a copy of `obj` with any dict key in `keys_to_strip` removed,
    at any nesting depth (inside dicts and lists alike)."""
    if isinstance(obj, dict):
        return {k: _strip_keys_recursive(v, keys_to_strip) for k, v in obj.items() if k not in keys_to_strip}
    if isinstance(obj, list):
        return [_strip_keys_recursive(item, keys_to_strip) for item in obj]
    return obj


def clean_completion(completion_text: str, strip_keys=("span",)) -> str:
    """Removes the given keys (default: `"span"` — the numeric
    `[[start, end], ...]` char-offset annotation some grounding schemas
    carry alongside `anchor_text`/`anchor_type`) from a completion's JSON
    before it's used as an SFT training target.

    Rationale: `anchor_text`/`anchor_type` are a real extraction/labeling
    task worth training the model on, but the numeric character span is a
    plain string-search result that can be computed from an already-generated
    anchor_text by locating it in the input text. There's
    nothing for the model to learn from memorizing offset arithmetic, and
    training on it teaches a habit (confidently-stated numbers that are
    usually wrong) worth avoiding rather than reinforcing.

    Falls back to the original text unchanged if it isn't valid JSON, so a
    malformed row doesn't crash the whole load — it's just left as-is. Completions
    that are not a JSON object or array (linking answers such as "28721" or
    "None of the candidates") are always returned unchanged.
    Pass `strip_keys=()` to disable and use completions verbatim.

    Completions from compile_extraction_prompts_detailed_schema.py already have
    no spans, so this is a no-op for them apart from re-serializing. The JSON is
    re-serialized with ensure_ascii=False so non-ASCII text ("Suárez") stays as
    written instead of becoming "\\u00e1" escapes the model would learn to emit.
    """
    if not strip_keys:
        return completion_text
    try:
        obj = json.loads(completion_text)
    except (json.JSONDecodeError, TypeError):
        return completion_text
    if not isinstance(obj, (dict, list)):
        # e.g. a linking answer "28721", which JSON reads as a number: keep it exactly as written
        return completion_text
    obj = _strip_keys_recursive(obj, set(strip_keys))
    return json.dumps(obj, ensure_ascii=False, indent=2)


def load_sft_dataset(
    jsonl_path,
    tokenizer=None,
    max_length: int = 4096,
    strip_completion_keys=("span",),
) -> Dataset:
    """messages + completion -> a single conversational `messages` column,
    with the completion appended as the assistant turn, ready for
    TRL's SFTTrainer conversational format. Works with either the messages
    file or the full file: only `messages`, `completion` and `category` are read.

    `jsonl_path` can be one path or a list of paths (e.g. an extraction file and a
    linking file); their rows are combined into one dataset, which the trainer
    shuffles. Each row gets a `task` column ("extraction" / "linking"). Linking rows
    have no category field, so it is derived from the index ("1_Airport_dev_3" ->
    "1_Airport").

    If `tokenizer` is given, logs the real full-sequence (prompt +
    completion) token-length distribution for this file — the number you
    actually need for a training-time estimate, not a guess.

    `strip_completion_keys` (default `("span",)`): removed from the
    completion's JSON before it's used as the training target — see
    `clean_completion`. Pass `()` to train on completions verbatim.

    (An earlier version of this function could exclude anchor_text values
    themselves from the SFT loss via a `mask_value_keys` argument. That's
    been reverted: anchor_text/anchor_type are meant to be genuinely
    LLM-generated. What actually shouldn't be shown to the model is the
    numeric `span` offsets, handled above.)
    """
    paths = [jsonl_path] if isinstance(jsonl_path, str) else list(jsonl_path)
    rows = []
    for path in paths:
        file_rows = []
        for s in _read_jsonl(path):
            task = detect_task(s)
            completion = clean_completion(s["completion"], strip_keys=strip_completion_keys)
            full_messages = list(s["messages"]) + [{"role": "assistant", "content": completion}]
            category = s.get("category") or _category_from_index(s.get("index"))
            file_rows.append({"messages": full_messages, "category": category, "task": task})

        if tokenizer is not None:
            rendered = [
                tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False)
                for r in file_rows
            ]
            _log_prompt_lengths(path, rendered, tokenizer, warn_over=max_length)
        rows.extend(file_rows)

    if len(paths) > 1:
        counts = {}
        for r in rows:
            counts[r["task"]] = counts.get(r["task"], 0) + 1
        print(f"  combined {len(paths)} files: {len(rows)} rows ({counts})")
    # one Dataset.from_list over all rows, so column types are inferred jointly
    return Dataset.from_list(rows)