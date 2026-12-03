#!/usr/bin/env python3
"""
Build the paper's result tables from the evaluate.py scores under results/.

    python scripts/paper_tables.py                       # reads results/, writes paper_tables/
    python scripts/paper_tables.py --results results --out paper_tables

Every number is read from a pipeline run's scores.json (found and described as in
plot_results.py: model from the folder, split and in/out-of-domain side from its settings);
nothing is typed in. Writes to --out:

  tables.tex   the four tables (booktabs), best value per column in bold
  tables.md    the same as Markdown, for the README and for checking
  readme.md    the README's and model cards' tables (epochs with all test metrics; GGUF)
  sources.md   for every cell's row, the scores.json it came from

Tables (all: full pipeline on the multi-sentence documents, scores in %):
  1. main          test split: triples (AEVS Partial / Strict / Exact), end-to-end linking
                   (P / R / F1), structural similarity, schema conformance, anchor recall
                   by type (entity / relation / literal)
  2. quantization  test split: every model size in bf16, Q8_0, Q6_K and Q4_K_M
  3. domains       WebNLG 2020 held-out domains: in-domain vs out-of-domain, regular vs
                   held-out (*) models
  4. epochs        dev and test against the number of training epochs (8B)

"Exact" is triples.exact: a triple counts when it matches a gold triple exactly after the
WebNLG normalization, pooled over all triples. A missing run is printed and shown as "--".
The rows are set in ROWS_* below; change the model names there if your folders differ.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_results import describe  # noqa: E402

# ---------------------------------------------------------------- rows
# (label, [model folder names, first found is used]); "" = a midrule
GPT = ("GPT-6-luna", ["gpt-6-luna", "gpt_luna_6", "GPT-6-luna"])
BEST8 = ["Qwen3-8B-GO-KGC", "Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch2"]

ROWS_MAIN = [
    GPT, "",
    ("Qwen3-8B (base)", ["Qwen3-8B"]),
    ("GO-KGC 8B, 1 epoch", ["Qwen3-8B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 8B, 4 epochs", BEST8),
    ("GO-KGC 8B, 4 epochs, Q4\\_K\\_M", ["Qwen3-8B-GO-KGC-joint-gguf-Q4_K_M"]), "",
    ("Qwen3-14B (base)", ["Qwen3-14B"]),
    ("GO-KGC 14B, 1 epoch", ["Qwen3-14B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 14B, 1 epoch, Q4\\_K\\_M", ["Qwen3-14B-GO-KGC-joint-gguf-Q4_K_M"]), "",
    ("Qwen3-32B (base)", ["Qwen3-32B"]),
    ("GO-KGC 32B, 1 epoch", ["Qwen3-32B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 32B, 1 epoch, Q4\\_K\\_M", ["Qwen3-32B-GO-KGC-joint-gguf-Q4_K_M"]),
]

# bf16 sizes: parameters x 2 bytes (Qwen3-8B 8.2B, 14B 14.8B, 32B 32.8B); GGUF: the files
SIZE_GB = {"8B": {"bf16": 16.4, "Q8_0": 8.7, "Q6_K": 6.7, "Q4_K_M": 5.0},
           "14B": {"bf16": 29.5, "Q8_0": 15.7, "Q6_K": 12.1, "Q4_K_M": 9.0},
           "32B": {"bf16": 65.5, "Q8_0": 34.8, "Q6_K": 26.9, "Q4_K_M": 19.8}}
FULL = {"8B": BEST8, "14B": ["Qwen3-14B-GO-KGC-sft-joint-epoch1"], "32B": ["Qwen3-32B-GO-KGC-sft-joint-epoch1"]}
EPOCHS_OF = {"8B": 4, "14B": 1, "32B": 1}

ROWS_DOMAINS = [
    GPT, "",
    ("Qwen3-8B (base)", ["Qwen3-8B"]),
    ("GO-KGC 8B", ["Qwen3-8B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 8B*", ["Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1"]), "",
    ("Qwen3-14B (base)", ["Qwen3-14B"]),
    ("GO-KGC 14B", ["Qwen3-14B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 14B*", ["Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1"]), "",
    ("Qwen3-32B (base)", ["Qwen3-32B"]),
    ("GO-KGC 32B", ["Qwen3-32B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 32B*", ["Qwen3-32B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1"]),
]

ROWS_EPOCHS = [(1, ["Qwen3-8B-GO-KGC-sft-joint-epoch1"]), (2, ["Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1"])] + \
    [(2 + n, [f"Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch{n}"] + (BEST8[:1] if n == 2 else []))
     for n in range(1, 6)]
CHOSEN_EPOCH = 4

# ---------------------------------------------------------------- metrics


def dig(s, *keys):
    for k in keys:
        if not isinstance(s, dict) or s.get(k) is None:
            return None
        s = s[k]
    return 100 * float(s)


M = {
    "partial": lambda s: dig(s, "extraction", "overall", "triples", "partial", "f1"),
    "strict": lambda s: dig(s, "extraction", "overall", "triples", "strict", "f1"),
    "exact": lambda s: dig(s, "extraction", "overall", "triples", "exact", "f1"),
    "link_p": lambda s: dig(s, "linking", "end_to_end", "precision"),
    "link_r": lambda s: dig(s, "linking", "end_to_end", "recall"),
    "link_f1": lambda s: dig(s, "linking", "end_to_end", "f1"),
    "ss": lambda s: dig(s, "extraction", "overall", "oskgc", "ss"),
    "type_f1": lambda s: dig(s, "extraction", "overall", "oskgc", "type_f1"),
    "anchor_f1": lambda s: dig(s, "extraction", "overall", "grounding", "anchor_detection", "f1"),
    "conf": lambda s: dig(s, "extraction", "overall", "schema", "conformant_rate"),
    "anc_e": lambda s: dig(s, "extraction", "overall", "grounding", "anchor_recall_by_gold_type", "entity", "recall"),
    "anc_r": lambda s: dig(s, "extraction", "overall", "grounding", "anchor_recall_by_gold_type", "relation", "recall"),
    "anc_l": lambda s: dig(s, "extraction", "overall", "grounding", "anchor_recall_by_gold_type", "literal", "recall"),
}

# ---------------------------------------------------------------- reading


def load(root):
    """{(model, split, side): (scores, path)} for every pipeline run; newest wins."""
    runs = {}
    for p in sorted(Path(root).rglob("scores.json")):
        try:
            s, model, part, split, side = describe(p, Path(root))
        except Exception as e:
            print(f"skip {p}: {e}", file=sys.stderr)
            continue
        if part != "pipeline" or not split:
            continue
        key = (model, split, side)
        if key in runs and p.stat().st_mtime < runs[key][1].stat().st_mtime:
            continue
        runs[key] = (s, p)
    return runs


class Table:
    def __init__(self, runs):
        self.runs, self.missing, self.sources = runs, [], []

    def get(self, label, names, split, side, metrics):
        for n in names:
            if (n, split, side) in self.runs:
                s, p = self.runs[(n, split, side)]
                self.sources.append(f"| {label} | {split}, {side} | `{p}` |")
                return [M[m](s) for m in metrics]
        self.missing.append(f"{label}: no pipeline run {split}/{side} for {' or '.join(names)}")
        return [None] * len(metrics)

# ---------------------------------------------------------------- output


def fmt(v):
    return "--" if v is None else f"{v:.1f}"


def best_of(rows):
    """Index of the best (highest) value per column, over the data rows."""
    data = [r[1] for r in rows if r]
    out = []
    for j in range(len(data[0]) if data else 0):
        vals = [round(r[j], 1) for r in data if r[j] is not None]
        out.append(max(vals) if vals else None)
    return out


def render(title, caption, label, head_tex, head_md, rows, bold=True, wide=False):
    best = best_of(rows) if bold else []

    def cell(v, j, tex):
        s = fmt(v)
        if bold and v is not None and round(v, 1) == best[j]:
            return f"\\textbf{{{s}}}" if tex else f"**{s}**"
        return s
    ncol = len(next(r for r in rows if r)[1])
    tex = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\small",
           "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\textwidth}{!}{%" if wide else "{%",
           f"\\begin{{tabular}}{{l{'r' * ncol}}}", "\\toprule", *head_tex, "\\midrule"]
    md = [f"### {title}", "", *head_md]
    for r in rows:
        if not r:
            tex.append("\\midrule")
            continue
        lab, vals = r
        tex.append(f"{lab} & " + " & ".join(cell(v, j, True) for j, v in enumerate(vals)) + " \\\\")
        md.append(f"| {lab.replace(chr(92), '')} | " + " | ".join(cell(v, j, False) for j, v in enumerate(vals)) + " |")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(tex), "\n".join(md + [""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder searched for scores.json (default results)")
    ap.add_argument("--out", default="paper_tables", help="where the tables go (default paper_tables)")
    a = ap.parse_args()
    runs = load(a.results)
    if not runs:
        sys.exit(f"no pipeline scores.json under {a.results}")
    T = Table(runs)
    tex, md = [], []

    # 1. main
    cols = ["partial", "strict", "exact", "link_p", "link_r", "link_f1", "ss", "conf", "anc_e", "anc_r", "anc_l"]
    rows = [r and (r[0], T.get(r[0], r[1], "test", "all", cols)) for r in ROWS_MAIN]
    t, m = render(
        "Table 1. Full pipeline, test split",
        "Full pipeline on the GO-KGC test documents (sliding windows, extraction, merging, linking), "
        "scores in \\%. Triples: AEVS Partial, Strict and Exact F1; Exact counts a triple when it "
        "matches a gold triple exactly, pooled over all triples. Linking: end-to-end over all gold "
        "mentions, with candidates from the GO-KGC dictionary (which contains the gold pages, so "
        "linking is optimistic). SS: OSKGC structural similarity. Conf.: share of triples that fit "
        "the ontology. Anchors: recall of the gold anchors by type. One run each, greedy decoding.",
        "tab:main",
        ["& \\multicolumn{3}{c}{Triples} & \\multicolumn{3}{c}{Linking} & & & \\multicolumn{3}{c}{Anchor recall} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){10-12}",
         "Model & Partial & Strict & Exact & P & R & F1 & SS & Conf. & Ent. & Rel. & Lit. \\\\"],
        ["| Model | Partial | Strict | Exact | Link P | Link R | Link F1 | SS | Conf. | Anchor ent. | Anchor rel. | Anchor lit. |",
         "|---|" + "---|" * 11],
        rows, wide=True)
    tex.append(t)
    md.append(m)

    # 2. quantization
    rows = []
    for size in ("8B", "14B", "32B"):
        if rows:
            rows.append("")
        ep = EPOCHS_OF[size]
        for q in ("bf16", "Q8_0", "Q6_K", "Q4_K_M"):
            names = FULL[size] if q == "bf16" else [f"Qwen3-{size}-GO-KGC-joint-gguf-{q}"]
            lab = f"GO-KGC {size} ({ep} ep.), {q.replace('_', chr(92) + '_')}"
            vals = T.get(lab, names, "test", "all", ["exact", "link_f1", "ss", "conf"])
            rows.append((lab, [SIZE_GB[size][q]] + vals))
    t, m = render(
        "Table 2. Quantization, test split",
        "Full-precision (bf16, served with vLLM) and GGUF versions (llama.cpp) of each model on the "
        "GO-KGC test documents, scores in \\%; size in GB. The 8B model was trained for 4 epochs, "
        "the 14B and 32B models for 1.",
        "tab:quant",
        ["Model & Size & Exact & Link F1 & SS & Conf. \\\\"],
        ["| Model | Size (GB) | Exact | Link F1 | SS | Conf. |", "|---|---|---|---|---|---|"],
        rows, bold=False)
    tex.append(t)
    md.append(m)

    # 3. domains
    cols = ["partial", "strict", "exact", "link_f1"]
    rows = [r and (r[0], T.get(r[0], r[1], "test", "in", cols) + T.get(r[0], r[1], "test", "out", cols))
            for r in ROWS_DOMAINS]
    t, m = render(
        "Table 3. Held-out domains (WebNLG 2020), test split",
        "Generalisation to unseen domains: the test documents of the domains WebNLG 2020 held out "
        "(out-of-domain) and of the other domains (in-domain), scores in \\%. GO-KGC: trained on "
        "all domains; GO-KGC*: trained without the held-out domains; both 1 epoch.",
        "tab:domains",
        ["& \\multicolumn{4}{c}{In-domain} & \\multicolumn{4}{c}{Out-of-domain} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Model & Partial & Strict & Exact & Link F1 & Partial & Strict & Exact & Link F1 \\\\"],
        ["| Model | In: Partial | In: Strict | In: Exact | In: Link F1 | Out: Partial | Out: Strict | Out: Exact | Out: Link F1 |",
         "|---|" + "---|" * 8],
        rows, wide=True)
    tex.append(t)
    md.append(m)

    # 4. epochs
    rows = []
    for ep, names in ROWS_EPOCHS:
        lab = f"{ep}" + (" (GO-KGC 8B)" if ep == CHOSEN_EPOCH else "")
        rows.append((lab, T.get(f"epoch {ep}", names, "dev", "all", ["exact", "link_f1"])
                     + T.get(f"epoch {ep}", names, "test", "all", ["exact", "link_f1"])))
    t, m = render(
        "Table 4. Training epochs (8B), dev and test",
        "Qwen3-8B fine-tuned for 1 to 7 epochs: full pipeline on the dev and test documents, scores in "
        "\\%. The released model (4 epochs) was chosen on the dev set among 2 to 7 epochs (the "
        "1-epoch model was not run on dev); the test set was not used to choose.",
        "tab:epochs",
        ["& \\multicolumn{2}{c}{Dev} & \\multicolumn{2}{c}{Test} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "Epochs & Exact & Link F1 & Exact & Link F1 \\\\"],
        ["| Epochs | Dev Exact | Dev Link F1 | Test Exact | Test Link F1 |", "|---|---|---|---|---|"],
        rows)
    tex.append(t)
    md.append(m)

    # the README's tables (Markdown only)
    readme = []
    rows = []
    for ep, names in ROWS_EPOCHS[1:]:
        lab = f"**{ep} (Qwen3-8B-GO-KGC)**" if ep == CHOSEN_EPOCH else f"{ep}"
        rows.append((lab, T.get(f"epoch {ep}", names, "dev", "all", ["exact", "link_f1"])
                     + T.get(f"epoch {ep}", names, "test", "all",
                             ["exact", "type_f1", "ss", "anchor_f1", "conf", "link_f1"])))
    readme.append(render("README: training epochs (8B)", "", "", [], [
        "| Training epochs | Dev triple F1 | Dev linking F1 | Test triple F1 | Test typing F1 | Test structural similarity | Test anchor F1 | Test schema conformance | Test linking F1 |",
        "|---|---|---|---|---|---|---|---|---|"], rows)[1])
    rows = [("Full precision (vLLM)", T.get("8B bf16", BEST8, "test", "all", ["exact", "link_f1"]))]
    for q in ("Q8_0", "Q6_K", "Q4_K_M"):
        rows.append((q, T.get(f"8B {q}", [f"Qwen3-8B-GO-KGC-joint-gguf-{q}"], "test", "all", ["exact", "link_f1"])))
    readme.append(render("README and model cards: GGUF (8B)", "", "", [], [
        "| Version | Test triple F1 | Test linking F1 |", "|---|---|---|"], rows, bold=False)[1])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.tex").write_text("% \\usepackage{booktabs,graphicx}\n" + "\n".join(tex), encoding="utf-8")
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (out / "readme.md").write_text("\n".join(readme), encoding="utf-8")
    (out / "sources.md").write_text("| Row | Split, side | scores.json |\n|---|---|---|\n"
                                    + "\n".join(T.sources) + "\n", encoding="utf-8")
    print(f"wrote {out}/tables.tex, tables.md, readme.md, sources.md")
    if T.missing:
        print(f"\n{len(T.missing)} cells not found (shown as --):", file=sys.stderr)
        for x in dict.fromkeys(T.missing):
            print("  " + x, file=sys.stderr)


if __name__ == "__main__":
    main()