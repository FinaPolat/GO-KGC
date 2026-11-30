"""Build extraction prompts for sentence windows over synthetic long documents.

    python build_window_prompts.py --data dev_full.jsonl --out_dir long_docs/ \
        --window 2 --stride 1 [--texts_per_doc 10]

--data is the full data file from compile_extraction_prompts_detailed_schema.py
(index, category, input_text, anchors, triplets, classes, relations, hierarchy,
messages). The texts of each category are joined into documents of --texts_per_doc
texts (default 10; 0 = one document per category), as prepare_data.py joins them; each
document is split into sentence windows, and every
window gets the category's prompt with the window in place of the input text.
All prompts of a category share one schema, so only the text changes.

Writes to --out_dir:
  documents_source.jsonl     doc-level gold, the --source for evaluate_all.py
  prompts_w<W>s<S>.jsonl     one prompt per window, input for the inference client
  windows_w<W>s<S>.jsonl     index -> doc_id, start, end (the client keeps only index)
  oracle_windows.jsonl       original sample index -> doc_id, start, end, so the
                             predictions on the original samples can be merged and
                             scored on the same documents (the reference run)
"""
import argparse
import json
from pathlib import Path

from .chunking import Chunker
from .documents import build_documents, document_source_row


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def with_text(messages, old_text, new_text):
    """Copy of the prompt with the input text replaced. The compile script writes
    the text with json.dumps; both ASCII settings are tried, and the text must
    occur exactly once in the user turn."""
    out = [dict(m) for m in messages]
    user = next(m for m in out if m["role"] == "user")
    for ascii_ in (True, False):
        old = json.dumps(old_text, ensure_ascii=ascii_)
        if user["content"].count(old) == 1:
            user["content"] = user["content"].replace(old, json.dumps(new_text, ensure_ascii=ascii_))
            return out
    raise ValueError(f"input text not found exactly once in the user prompt: {old_text[:60]!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--texts_per_doc", type=int, default=10,
                    help="texts joined per document; 0 = all texts of a category in one document; "
                         "use the same value as for prepare_data.py (default: 10)")
    args = ap.parse_args()

    records = read_jsonl(args.data)
    by_index = {r["index"]: r for r in records}
    docs = build_documents(records, args.texts_per_doc)
    chunker = Chunker(args.window, args.stride)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"w{args.window}s{args.stride}"

    source, prompts, windows, oracle, dropped = [], [], [], [], 0
    for d in docs:
        first = by_index[d["parts"][0]["index"]]
        row, n_dup = document_source_row(d, by_index)
        dropped += n_dup
        source.append(row)
        for p in d["parts"]:
            oracle.append({"index": p["index"], "doc_id": d["doc_id"], "start": p["start"], "end": p["end"]})
        for c in chunker.chunks(d["text"]):
            idx = f"{d['doc_id']}@{c.start}-{c.end}"
            prompts.append({"index": idx, "category": d["category"],
                            "messages": with_text(first["messages"], first["input_text"], c.text),
                            "completion": ""})
            windows.append({"index": idx, "doc_id": d["doc_id"], "start": c.start, "end": c.end})

    write_jsonl(out / "documents_source.jsonl", source)
    write_jsonl(out / f"prompts_{tag}.jsonl", prompts)
    write_jsonl(out / f"windows_{tag}.jsonl", windows)
    write_jsonl(out / "oracle_windows.jsonl", oracle)
    n_trip = sum(len(s["triplets"]) for s in source)
    print(f"{len(records)} samples -> {len(docs)} documents ({n_trip} gold triplets; "
          f"{dropped} repeated facts kept once), {len(prompts)} windows ({tag}) -> {out}/")


if __name__ == "__main__":
    main()