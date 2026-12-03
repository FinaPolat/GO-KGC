#!/usr/bin/env python3
"""
Build the paper's result tables from the evaluate.py scores under results/.

    python scripts/paper_tables.py                       # reads results/, writes paper_tables/
    python scripts/paper_tables.py --results results --out paper_tables

Every number is read from a pipeline run's scores.json (found and described as in
plot_results.py: model from the folder, split and in/out-of-domain side from its settings);
nothing is typed in. Writes to --out:

  tables.tex   the five tables (booktabs), best value per column in bold
  tables.md    the same as Markdown, for the README and for checking
  readme.md    the README's and model cards' tables (epochs with all test metrics; GGUF)
  sources.md   for every cell's row, the scores.json it came from

Tables (all: full pipeline on the multi-sentence documents, scores in %):
  1. main          test split: triples (AEVS Partial / Strict / Exact) and end-to-end linking
                   (P / R / F1)
  2. grounding     test split, the same runs: structural similarity, schema conformance, anchor
                   recall by type (entity / relation / literal)
  3. quantization  test split: every model size in bf16, Q8_0, Q6_K and Q4_K_M
  4. domains       WebNLG 2020 held-out domains: in-domain vs out-of-domain, regular vs
                   held-out (*) models
  5. epochs        dev and test against the number of training epochs (8B)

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

G = "#"   # ("#", title): a group heading (not used by the default tables)
Q4 = "Q4\\_K\\_M"
# (label, model folder names, training epochs, version); "" = a rule between blocks
ROWS_MAIN = [
    ("GPT-6-luna", GPT[1], "--", "--"),
    ("Qwen3-8B", ["Qwen3-8B"], "--", "bf16"),
    ("Qwen3-14B", ["Qwen3-14B"], "--", "bf16"),
    ("Qwen3-32B", ["Qwen3-32B"], "--", "bf16"),
    "",
    ("GO-KGC 8B", ["Qwen3-8B-GO-KGC-sft-joint-epoch1"], "1", "bf16"),
    ("GO-KGC 8B$^\\dagger$", BEST8, "4", "bf16"),
    ("GO-KGC 8B", ["Qwen3-8B-GO-KGC-joint-gguf-Q4_K_M"], "4", Q4),
    ("GO-KGC 14B", ["Qwen3-14B-GO-KGC-sft-joint-epoch1"], "1", "bf16"),
    ("GO-KGC 14B", ["Qwen3-14B-GO-KGC-joint-gguf-Q4_K_M"], "1", Q4),
    ("GO-KGC 32B", ["Qwen3-32B-GO-KGC-sft-joint-epoch1"], "1", "bf16"),
    ("GO-KGC 32B", ["Qwen3-32B-GO-KGC-joint-gguf-Q4_K_M"], "1", Q4),
]

# bf16 sizes: parameters x 2 bytes (Qwen3-8B 8.2B, 14B 14.8B, 32B 32.8B); GGUF: the files
SIZE_GB = {"8B": {"bf16": 16.4, "Q8_0": 8.7, "Q6_K": 6.7, "Q4_K_M": 5.0},
           "14B": {"bf16": 29.5, "Q8_0": 15.7, "Q6_K": 12.1, "Q4_K_M": 9.0},
           "32B": {"bf16": 65.5, "Q8_0": 34.8, "Q6_K": 26.9, "Q4_K_M": 19.8}}
FULL = {"8B": BEST8, "14B": ["Qwen3-14B-GO-KGC-sft-joint-epoch1"], "32B": ["Qwen3-32B-GO-KGC-sft-joint-epoch1"]}
EPOCHS_OF = {"8B": 4, "14B": 1, "32B": 1}

ROWS_DOMAINS = [
    ("GPT-6-luna", GPT[1]),
    ("Qwen3-8B", ["Qwen3-8B"]),
    ("Qwen3-14B", ["Qwen3-14B"]),
    ("Qwen3-32B", ["Qwen3-32B"]),
    "",
    ("GO-KGC 8B", ["Qwen3-8B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 8B*", ["Qwen3-8B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1"]),
    ("GO-KGC 14B", ["Qwen3-14B-GO-KGC-sft-joint-epoch1"]),
    ("GO-KGC 14B*", ["Qwen3-14B-GO-KGC-sft-joint-heldout-webnlg2020-epoch1"]),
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


def fmt(v, signed=False, tex=True):
    if isinstance(v, str):
        return v if tex else v.replace("\\_", "_").replace("--", "\u2013")
    if v is None:
        return "--"
    if signed:
        s = f"{v:+.1f}"
        return s.replace("-", "$-$") if tex else s.replace("-", "\u2212")
    return f"{v:.1f}"


def ranks(rows, skip):
    """Best and second-best value per column (highest is best), over the data rows."""
    data = [r[1] for r in rows if r and r[0] != G]
    out = []
    for j in range(len(data[0]) if data else 0):
        vals = sorted({round(r[j], 1) for r in data if isinstance(r[j], (int, float))}, reverse=True)
        out.append((None, None) if j in skip or not vals else (vals[0], vals[1] if len(vals) > 1 else None))
    return out


def render(title, caption, label, head_tex, head_md, rows, bold=True, skip=(), signed=(),
           size="\\footnotesize", sep="4pt"):
    """rows: (label, values), (G, group title) or "" (a rule). Best per column in bold, second
    best underlined (not for the columns in skip); columns in signed are shown with a sign."""
    rk = ranks(rows, set(skip)) if bold else []
    first_vals = next(r[1] for r in rows if r and r[0] != G)
    ncol = len(first_vals)
    text_cols = next((k for k, v in enumerate(first_vals) if not isinstance(v, str)), ncol)

    def cell(v, j, tex):
        s = fmt(v, j in signed, tex)
        if bold and isinstance(v, (int, float)):
            b, s2 = rk[j]
            if round(v, 1) == b:
                return f"\\textbf{{{s}}}" if tex else f"**{s}**"
            if round(v, 1) == s2:
                return f"\\underline{{{s}}}" if tex else f"_{s}_"
        return s
    tex = ["\\begin{table}[tb]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
           f"\\setlength{{\\tabcolsep}}{{{sep}}}",
           f"\\begin{{tabular}}{{@{{}}l{text_cols * 'c'}{'r' * (ncol - text_cols)}@{{}}}}", "\\toprule",
           *head_tex, "\\midrule"]
    md = [f"### {title}", "", *head_md]
    indent, first = False, True
    for r in rows:
        if not r:
            tex.append("\\midrule")
            continue
        if r[0] == G:
            if not first:
                tex.append("\\addlinespace[2pt]")
            tex.append(f"\\multicolumn{{{ncol + 1}}}{{@{{}}l}}{{\\textit{{{r[1]}}}}} \\\\")
            md.append(f"| *{r[1]}* |" + " |" * ncol)
            indent, first = True, False
            continue
        first = False
        lab, vals = r
        tex.append(("\\quad " if indent else "") + f"{lab} & "
                   + " & ".join(cell(v, j, True) for j, v in enumerate(vals)) + " \\\\")
        plain = lab.replace("\\quad ", "&nbsp;&nbsp;").replace("\\_", "_").replace("$^\\dagger$", " \u2020").replace("\\", "")
        md.append(f"| {'&nbsp;&nbsp;' if indent else ''}{plain} | "
                  + " | ".join(cell(v, j, False) for j, v in enumerate(vals)) + " |")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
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

    def build(spec, fn):
        return [r if (not r or r[0] == G) else (r[0], fn(r)) for r in spec]

    # 1. main: triples and linking
    cols = ["partial", "strict", "exact", "link_p", "link_r", "link_f1"]
    rows = build(ROWS_MAIN, lambda r: [r[2], r[3]] + T.get(f"{r[0]} {r[3]}", r[1], "test", "all", cols))
    t, m = render(
        "Table 1. Full pipeline, test split: triples and linking",
        "Results of the full pipeline (sliding windows, extraction, merging, linking) on the "
        "GO-KGC test documents, in \\%. \\emph{Triples}: AEVS F1 with partial, strict and exact "
        "matching; exact counts a triple only if it matches a gold triple, pooled over all triples. "
        "\\emph{Linking}: end-to-end precision, recall and F1 over all gold mentions, with "
        "candidates from the GO-KGC dictionary (which contains the gold pages). \\emph{Ep.}: "
        "training epochs; \\emph{Version}: full precision (bf16) or the 4-bit GGUF version "
        "(Q4\\_K\\_M). $^\\dagger$The released model. Best in bold, second best underlined; one run "
        "each, greedy decoding.",
        "tab:main",
        ["& & & \\multicolumn{3}{c}{Triples} & \\multicolumn{3}{c}{Linking} \\\\",
         "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}",
         "Model & Ep. & Version & Partial & Strict & Exact & P & R & F1 \\\\"],
        ["| Model | Ep. | Version | Partial | Strict | Exact | Link P | Link R | Link F1 |",
         "|---|" + "---|" * 8],
        rows)
    tex.append(t)
    md.append(m)

    # 2. ontology and grounding
    cols = ["ss", "conf", "anc_e", "anc_r", "anc_l"]
    rows = build(ROWS_MAIN, lambda r: [r[2], r[3]] + T.get(f"{r[0]} {r[3]}", r[1], "test", "all", cols))
    t, m = render(
        "Table 2. Full pipeline, test split: ontology and grounding",
        "How well the extracted graphs fit the ontology and the text, for the runs of "
        "Table~\\ref{tab:main}, in \\%. \\emph{SS}: OSKGC structural similarity of the predicted "
        "and gold types, using the class hierarchy. \\emph{Conformance}: triples whose relation is "
        "in the ontology and whose subject and object types fit its domain and range. "
        "\\emph{Anchor recall}: gold entity, relation and literal anchors found in the text. Best "
        "in bold, second best underlined.",
        "tab:grounding",
        ["& & & & & \\multicolumn{3}{c}{Anchor recall} \\\\",
         "\\cmidrule(l){6-8}",
         "Model & Ep. & Version & SS & Conformance & Entity & Relation & Literal \\\\"],
        ["| Model | Ep. | Version | SS | Conformance | Anchor recall: entity | relation | literal |",
         "|---|" + "---|" * 7],
        rows)
    tex.append(t)
    md.append(m)

    # 2. quantization: versions as rows, model sizes side by side
    rows = []
    for q in ("bf16", "Q8_0", "Q6_K", "Q4_K_M"):
        vals = []
        for size in ("8B", "14B", "32B"):
            names = FULL[size] if q == "bf16" else [f"Qwen3-{size}-GO-KGC-joint-gguf-{q}"]
            vals += [SIZE_GB[size][q]] + T.get(f"{size} {q}", names, "test", "all", ["exact", "link_f1"])
        rows.append((q.replace("_", "\\_"), vals))
    t, m = render(
        "Table 3. Quantization, test split",
        "Full-precision (bf16, served with vLLM) and quantized GGUF versions (served with llama.cpp) "
        "of the GO-KGC models on the test documents, in \\%. GB: file size; Exact: triple F1 with "
        "exact matching; Link: end-to-end linking F1. The 8B model was trained for 4 epochs, the "
        "14B and 32B models for 1.",
        "tab:quant",
        ["& \\multicolumn{3}{c}{GO-KGC 8B} & \\multicolumn{3}{c}{GO-KGC 14B} & \\multicolumn{3}{c}{GO-KGC 32B} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
         "Version & GB & Exact & Link & GB & Exact & Link & GB & Exact & Link \\\\"],
        ["| Version | 8B GB | 8B Exact | 8B Link F1 | 14B GB | 14B Exact | 14B Link F1 | 32B GB | 32B Exact | 32B Link F1 |",
         "|---|" + "---|" * 9],
        rows, bold=False)
    tex.append(t)
    md.append(m)

    # 4. domains: in, out, and for a held-out model (*) the cost of leaving the domains out
    # of training: its out-of-domain Exact minus that of the same size trained on all domains
    cols = ["partial", "strict", "exact", "link_f1"]
    regular = {r[0]: r[1] for r in ROWS_DOMAINS if r and not r[0].endswith("*")}

    def dom(r):
        i_, o_ = T.get(r[0], r[1], "test", "in", cols), T.get(r[0], r[1], "test", "out", cols)
        d = None
        if r[0].endswith("*") and r[0][:-1] in regular:
            o_reg = T.get(r[0][:-1], regular[r[0][:-1]], "test", "out", ["exact"])[0]
            d = o_[2] - o_reg if o_[2] is not None and o_reg is not None else None
        return i_ + o_ + [d if d is not None else "--"]
    rows = build(ROWS_DOMAINS, dom)
    t, m = render(
        "Table 4. Held-out domains (WebNLG 2020), test split",
        "Generalisation to unseen domains, in \\%: the test documents of the domains held out in "
        "WebNLG 2020 (out-of-domain) and of the other domains (in-domain). GO-KGC: trained on all "
        "domains; GO-KGC*: trained without the held-out domains; both for 1 epoch. $\\Delta$: "
        "out-of-domain Exact of GO-KGC* minus that of GO-KGC of the same size, i.e.\\ what leaving "
        "the domains out of training costs. Best in bold, second best underlined.",
        "tab:domains",
        ["& \\multicolumn{4}{c}{In-domain} & \\multicolumn{4}{c}{Out-of-domain} & \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Model & Part. & Strict & Exact & Link & Part. & Strict & Exact & Link & $\\Delta$ \\\\"],
        ["| Model | In: Partial | In: Strict | In: Exact | In: Link F1 | Out: Partial | Out: Strict | Out: Exact | Out: Link F1 | Δ (GO-KGC* − GO-KGC, Out Exact) |",
         "|---|" + "---|" * 9],
        rows, skip=(8,), signed=(8,), size="\\scriptsize", sep="3.5pt")
    tex.append(t)
    md.append(m)

    # 4. epochs
    rows = []
    for ep, names in ROWS_EPOCHS:
        lab = f"{ep}" + ("$^\\dagger$" if ep == CHOSEN_EPOCH else "")
        rows.append((lab, T.get(f"epoch {ep}", names, "dev", "all", ["exact", "link_f1"])
                     + T.get(f"epoch {ep}", names, "test", "all", ["exact", "link_f1"])))
    t, m = render(
        "Table 5. Training epochs (8B), dev and test",
        "GO-KGC 8B after 1 to 7 training epochs: full pipeline on the dev and test documents, in \\%. "
        "Exact: triple F1 with exact matching; Link: end-to-end linking F1. $^\\dagger$The released "
        "model, chosen on the dev set; the test set was not used to choose. Best in bold, second "
        "best underlined.",
        "tab:epochs",
        ["& \\multicolumn{2}{c}{Dev} & \\multicolumn{2}{c}{Test} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
         "Epochs & Exact & Link & Exact & Link \\\\"],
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
    (out / "tables.tex").write_text("% needs \\usepackage{booktabs}\n" + "\n".join(tex), encoding="utf-8")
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