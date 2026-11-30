"""One markdown table from several evaluate.py results, for the model card.

    python ollama/summarize_eval.py "bf16 (vLLM)=results/dev_vllm" Q8_0=results/dev_ollama_Q8_0 \\
        Q6_K=results/dev_ollama_Q6_K Q4_K_M=results/dev_ollama_Q4_K_M --out ollama_build/eval_table.md

Each argument is <label>=<evaluate.py --output_dir>; its scores.json is read.
"""
import argparse
import json
from pathlib import Path

COLUMNS = [  # header, path in scores.json
    ("strict F1", ("extraction", "overall", "triples", "strict", "f1")),
    ("exact F1", ("extraction", "overall", "triples", "exact", "f1")),
    ("type F1", ("extraction", "overall", "oskgc", "type_f1")),
    ("SS", ("extraction", "overall", "oskgc", "ss")),
    ("anchor F1", ("extraction", "overall", "grounding", "anchor_detection", "f1")),
    ("schema-conformant", ("extraction", "overall", "schema", "conformant_rate")),
    ("linking acc.", ("linking", "accuracy")),
    ("end-to-end linking F1", ("linking", "end_to_end", "f1")),
]


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def row(label, scores):
    cells = [label] + ["n/a" if get(scores, p) is None else f"{get(scores, p):.3f}" for _, p in COLUMNS]
    pipe = scores.get("pipeline") or {}
    bad = (pipe.get("windows_unparseable", 0) or 0) + (pipe.get("windows_failed_request", 0) or 0)
    cells.append(f"{bad} / {pipe.get('windows_truncated', 0) or 0} of {pipe['windows']}" if pipe.get("windows") else "n/a")
    return "| " + " | ".join(cells) + " |"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="LABEL=DIR")
    ap.add_argument("--out", help="write the table here (default: print only)")
    a = ap.parse_args()
    head = ["version"] + [h for h, _ in COLUMNS] + ["unusable / truncated windows"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for item in a.runs:
        label, _, folder = item.partition("=")
        path = Path(folder) / "scores.json"
        if not path.is_file():
            raise SystemExit(f"{path} not found (argument {item!r})")
        lines.append(row(label, json.loads(path.read_text(encoding="utf-8"))))
    table = "\n".join(lines) + "\n"
    print(table)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(table, encoding="utf-8")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
