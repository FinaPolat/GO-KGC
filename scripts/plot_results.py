#!/usr/bin/env python3
"""
Collect every evaluate.py result under results/ and plot them.

    python scripts/plot_results.py                       # reads results/, writes figures/
    python scripts/plot_results.py --results results --out figures --format pdf

Each results folder is described by its scores.json, not by its name: the split comes from
settings.source, independent tasks vs full pipeline from settings.predictions / run_dir, and the
in-domain / out-of-domain side from settings.domains / excluded_domains. The model name
comes from the folder: results/<split>_<model>/ (what run_gokgc.sh writes, also inside a group
folder such as results/FT_epochs/) or results/<model>/<anything>/ (components_dev, pipeline_in, ...). When the same model, part,
split and side were scored twice, the newest scores.json is used.

Writes to --out:
  summary.csv            one row per scored run with the headline metrics (all runs found)
  summary.md             the same as a Markdown table
  models_test.<fmt>      test scores of every model (independent tasks and full pipeline), one panel per metric
  epochs.<fmt>           dev and test scores against the number of training epochs
  epochs_paper.<fmt>     the same for the paper: pipeline triple F1 and linking F1, LNCS width
  heldout.<fmt>          in-domain vs out-of-domain, regular vs held-out model, per size
A figure is skipped (with a note) when its runs are not found.

Epoch series (--epochs): total epochs = model; the default is this repo's 8B run:
  1 = Qwen3-8B-GO-KGC-sft-joint-epoch1, 2 = ...-plus1-epoch1, 3..7 = ...-plus1-cont-epoch1..5
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

# ---------------------------------------------------------------- metrics

# (key, label, kind, getter); kind says which part of the evaluation has it
METRICS = [
    # triple_f1 is AEVS exact (triples.exact, pooled), as in the paper's tables (paper_tables.py);
    # the OSKGC macro-average per text is kept in summary.csv as triple_f1_oskgc
    ("triple_f1", "Triple F1 (exact)", "both", lambda s: s["extraction"]["overall"]["triples"]["exact"]["f1"]),
    ("triple_f1_oskgc", "Triple F1 (OSKGC, per text)", "both",
     lambda s: s["extraction"]["overall"]["oskgc"]["triplet_f1"]),
    ("triple_f1_strict", "Triple F1 (strict, AEVS)", "both",
     lambda s: s["extraction"]["overall"]["triples"]["strict"]["f1"]),
    ("type_f1", "Typing F1", "both", lambda s: s["extraction"]["overall"]["oskgc"]["type_f1"]),
    ("ss", "Structural similarity", "both", lambda s: s["extraction"]["overall"]["oskgc"]["ss"]),
    ("anchor_f1", "Anchor F1", "both",
     lambda s: s["extraction"]["overall"]["grounding"]["anchor_detection"]["f1"]),
    ("conformant", "Schema conformance", "both",
     lambda s: s["extraction"]["overall"]["schema"]["conformant_rate"]),
    ("link_acc", "Linking accuracy", "independent", lambda s: s["linking"]["accuracy"]),
    ("link_f1", "Linking F1", "independent", lambda s: s["linking"]["f1"]),
    ("e2e_link_f1", "End-to-end linking F1", "pipeline", lambda s: s["linking"]["end_to_end"]["f1"]),
]
LABEL = {k: lab for k, lab, _, _ in METRICS}
# what the figures show, per part
# how the two parts of the evaluation are named in the figures: each task scored on its own,
# from gold inputs (extraction on single texts, linking on gold mentions), or the full pipeline
PART_LABEL = {"independent": "Independent", "pipeline": "Pipeline"}
SHOW = {"independent": ["triple_f1", "ss", "anchor_f1", "link_acc"],
        "pipeline": ["triple_f1", "ss", "anchor_f1", "e2e_link_f1"]}

# ---------------------------------------------------------------- reading


def get(s, fn):
    try:
        v = fn(s)
        return float(v) if v is not None else None
    except (KeyError, TypeError, ValueError):
        return None


def norm_model(name):
    # test_Qwen3_8B -> Qwen3-8B (the base models were run under both spellings)
    return re.sub(r"^(Qwen3)_(\d)", r"\1-\2", name)


def describe(path, root):
    """(model, part, split, side) of one scores.json, or None."""
    s = json.loads(path.read_text(encoding="utf-8"))
    st = s.get("settings", {})
    part = "pipeline" if st.get("run_dir") else "independent" if (st.get("predictions") or st.get(
        "linking_predictions")) else None
    src = (st.get("source") or st.get("linking_gold") or "").replace("\\", "/")
    split = next((x for x in ("dev", "test", "train") if re.search(rf"(^|/|_){x}(\.|/|_|$)", src)), None)
    side = "out" if st.get("domains") else "in" if st.get("excluded_domains") else "all"
    return s, norm_model(model_from(path.parent.relative_to(root).parts)), part, split, side


def model_from(rel):
    """The model of a results folder: the <model> of a <split>_<model> folder at any depth
    (results/test_X/, results/FT_epochs/test_X/), else the folder above the run's own folder
    (results/X/pipeline_in/), else the folder itself."""
    for part in reversed(rel):
        m = re.match(r"^(dev|test|train)_(.+)$", part)
        if m:
            return m.group(2)
    return rel[-2] if len(rel) >= 2 else rel[0]


def collect(root):
    runs = {}
    for p in sorted(Path(root).rglob("scores.json")):
        try:
            s, model, part, split, side = describe(p, Path(root))
        except Exception as e:   # unreadable or unexpected file
            print(f"skip {p}: {e}", file=sys.stderr)
            continue
        if not part or not split:
            print(f"skip {p}: cannot tell the part or split from its settings", file=sys.stderr)
            continue
        key = (model, part, split, side)
        if key in runs:
            old = runs[key]["path"]
            if p.stat().st_mtime < old.stat().st_mtime:
                print(f"note: {p} and {old} score the same run; using the newer {old}", file=sys.stderr)
                continue
            print(f"note: {old} and {p} score the same run; using the newer {p}", file=sys.stderr)
        row = {"model": model, "part": part, "split": split, "side": side, "path": p}
        for k, _, kind, fn in METRICS:
            if kind in ("both", part):
                row[k] = get(s, fn)
        runs[key] = row
    return runs


# ---------------------------------------------------------------- model names

def size_of(model):
    m = re.search(r"(\d+(?:\.\d+)?)B", model)
    return float(m.group(1)) if m else 0.0


def variant_of(model):
    if "GO-KGC" not in model:
        return "base" if "Qwen" in model else "other"
    if "heldout" in model:
        return "held-out"
    if "gguf" in model:
        q = re.search(r"(Q\d_K(?:_[SM])?|Q8_0)", model)
        return q.group(1) if q else "GGUF"
    if "plus1-cont" in model:
        e = re.search(r"epoch(\d+)$", model)
        return f"FT, {2 + int(e.group(1))} ep" if e else "FT cont."
    if "plus1" in model:
        return "FT, 2 ep"
    return "fine-tuned"


def short(model):
    s = size_of(model)
    size = (f"{s:g}B" if s else "")
    if "GO-KGC" not in model and "Qwen" not in model:
        return model                      # e.g. an API model: keep its name
    return f"{size} {variant_of(model)}".strip()


VARIANT_ORDER = ["base", "fine-tuned", "FT, 2 ep", "Q8_0", "Q6_K", "Q4_K_M", "held-out"]


def model_order(models):
    def k(m):
        v = variant_of(m)
        return (size_of(m) == 0, size_of(m), VARIANT_ORDER.index(v) if v in VARIANT_ORDER else 99, m)
    return sorted(models, key=k)


# ---------------------------------------------------------------- outputs

def write_tables(runs, out):
    cols = ["model", "part", "split", "side"] + [k for k, *_ in METRICS] + ["path"]
    order = {m: i for i, m in enumerate(model_order({r["model"] for r in runs.values()}))}
    rows = sorted(runs.values(), key=lambda r: (order[r["model"]], r["part"], r["split"], r["side"]))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})
    md = ["| Model | Part | Split | Side | " + " | ".join(LABEL[k] for k, *_ in METRICS) + " |",
          "|" + "---|" * (4 + len(METRICS))]
    for r in rows:
        md.append(f"| {r['model']} | {r['part']} | {r['split']} | {r['side']} | " + " | ".join(
            f"{100 * r[k]:.1f}" if isinstance(r.get(k), float) else "" for k, *_ in METRICS) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"-> {out / 'summary.csv'}, {out / 'summary.md'} ({len(rows)} runs)")


# Validated categorical palette (light mode), fixed order; text in neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VARIANT_COLOR = {"base": "#9c9c9c", "fine-tuned": SERIES[0], "FT, 2 ep": SERIES[0],
                 "Q8_0": SERIES[2], "Q6_K": SERIES[2], "Q4_K_M": SERIES[2], "held-out": SERIES[1]}


def style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
    })


def plot_models(plt, runs, out, fmt, exclude):
    """Test scores of every model; one row of panels per part, bars per model."""
    per_part = OrderedDict()
    for p in ("independent", "pipeline"):
        ms = model_order({k[0] for k in runs if k[1] == p and k[2] == "test" and k[3] == "all"
                          and not re.search(exclude, k[0])})
        if ms:
            per_part[p] = ms
    if not per_part:
        print("models_test: no test runs found; skipped")
        return
    ncol = max(len(SHOW[p]) for p in per_part)
    heights = [len(ms) + 2 for ms in per_part.values()]
    fig, axes = plt.subplots(len(per_part), ncol, figsize=(2.6 * ncol, 0.27 * sum(heights) + 0.8),
                             squeeze=False, gridspec_kw={"height_ratios": heights}, layout="constrained")
    used = set()
    for i, (part, models) in enumerate(per_part.items()):
        ys = list(range(len(models)))[::-1]
        for j, key in enumerate(SHOW[part]):
            ax = axes[i][j]
            vals = [runs[(m, part, "test", "all")].get(key) for m in models]
            colors = [VARIANT_COLOR.get(variant_of(m), SERIES[6]) for m in models]
            used.update(colors)
            ax.barh(ys, [100 * v if v is not None else 0 for v in vals], height=0.68, color=colors,
                    edgecolor="white", linewidth=1)
            for y, v in zip(ys, vals):
                ax.text(100 * v + 1 if v is not None else 1, y, f"{100 * v:.1f}" if v is not None else "n/a",
                        va="center", fontsize=7, color=INK if v is not None else INK2)
            ax.set_xlim(0, 110)
            ax.set_ylim(-0.7, len(models) - 0.3)
            ax.set_yticks(ys, [short(m) for m in models] if j == 0 else [])
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(LABEL[key], loc="left")
            if j == 0:
                ax.set_ylabel(PART_LABEL[part], fontweight="bold")
        for j in range(len(SHOW[part]), ncol):
            axes[i][j].axis("off")
    legend = [("#9c9c9c", "base model"), (SERIES[0], "fine-tuned (bf16)"), (SERIES[2], "fine-tuned, GGUF"),
              (SERIES[1], "held-out domains"), (SERIES[6], "other model (API)")]
    legend = [(c, t) for c, t in legend if c in used]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in legend], [t for _, t in legend],
               loc="outside lower center", ncol=len(legend))
    fig.suptitle("Test set, all domains (scores in %)", fontweight="bold")
    fig.savefig(out / f"models_test.{fmt}")
    plt.close(fig)
    print(f"-> {out / f'models_test.{fmt}'} ({len(set().union(*per_part.values()))} models)")


def parse_epochs(spec):
    pairs = []
    for item in spec.split(","):
        n, _, m = item.partition("=")
        pairs.append((int(n), m.strip()))
    return pairs


def plot_epochs(plt, runs, out, fmt, epochs):
    found = [(n, m) for n, m in epochs if any(k[0] == m for k in runs)]
    if len(found) < 2:
        print("epochs: fewer than 2 epochs found; skipped")
        return
    parts = [p for p in ("independent", "pipeline") if any(k[0] == m and k[1] == p for _, m in found for k in runs)]
    ncol = max(len(SHOW[p]) for p in parts)
    fig, axes = plt.subplots(len(parts), ncol, figsize=(2.5 * ncol, 2.3 * len(parts) + 0.6), squeeze=False,
                             layout="constrained")
    split_color = {"dev": SERIES[0], "test": SERIES[1]}
    xs_all = [n for n, _ in found]
    for i, part in enumerate(parts):
        for j, key in enumerate(SHOW[part]):
            ax = axes[i][j]
            for split in ("dev", "test"):
                pts = [(n, runs[(m, part, split, "all")][key]) for n, m in found
                       if (m, part, split, "all") in runs and runs[(m, part, split, "all")].get(key) is not None]
                if not pts:
                    continue
                x, y = zip(*pts)
                y = [100 * v for v in y]
                ax.plot(x, y, color=split_color[split], linewidth=2, marker="o", markersize=4.5,
                        markeredgecolor="white", markeredgewidth=1, label=split, zorder=3)
                best = max(range(len(y)), key=lambda t: y[t]) if split == "dev" else None
                if best is not None:   # the epoch you would choose: best on dev
                    ax.plot(x[best], y[best], marker="o", markersize=9, markerfacecolor="none",
                            markeredgecolor=INK, markeredgewidth=1.2, zorder=4)
                ax.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7, color=INK2)
            ax.set_xticks(xs_all)
            ax.set_xlim(min(xs_all) - 0.4, max(xs_all) + 0.9)
            ax.set_title(LABEL[key], loc="left")
            ax.grid(axis="x", visible=False)
            if i == len(parts) - 1:
                ax.set_xlabel("training epochs")
            if j == 0:
                ax.set_ylabel(PART_LABEL[part], fontweight="bold")
        for j in range(len(SHOW[part]), ncol):
            axes[i][j].axis("off")
    h = [plt.Line2D([], [], color=split_color[s], linewidth=2, marker="o", markersize=4.5) for s in ("dev", "test")]
    h.append(plt.Line2D([], [], linestyle="none", marker="o", markersize=9, markerfacecolor="none",
                        markeredgecolor=INK))
    fig.legend(h, ["dev", "test", "best on dev"], loc="outside lower center", ncol=3)
    fig.suptitle(f"{short(found[0][1]).split()[0]} model by number of training epochs (scores in %)",
                 fontweight="bold")
    fig.savefig(out / f"epochs.{fmt}")
    plt.close(fig)
    print(f"-> {out / f'epochs.{fmt}'} (epochs {', '.join(map(str, xs_all))})")


def plot_epochs_paper(plt, runs, out, fmt, epochs, chosen=4):
    """The paper's version: pipeline triple F1 (exact) and end-to-end linking F1, dev and test,
    LNCS text width, one shared y-axis so the two panels can be compared, the chosen epoch
    marked; no title (the caption is in LaTeX)."""
    found = [(n, m) for n, m in epochs if any(k[0] == m and k[1] == "pipeline" for k in runs)]
    if len(found) < 2:
        return
    keys = ["triple_f1", "e2e_link_f1"]
    split_color = {"dev": SERIES[0], "test": SERIES[1]}
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5}):
        fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.0), sharey=True, layout="constrained")
        xs = [n for n, _ in found]
        allv = []
        for ax, key in zip(axes, keys):
            for split in ("dev", "test"):
                pts = [(n, 100 * runs[(m, "pipeline", split, "all")][key]) for n, m in found
                       if (m, "pipeline", split, "all") in runs
                       and runs[(m, "pipeline", split, "all")].get(key) is not None]
                if not pts:
                    continue
                x, y = zip(*pts)
                allv += y
                ax.plot(x, y, color=split_color[split], linewidth=1.6, marker="o", markersize=3.5,
                        markeredgecolor="white", markeredgewidth=0.8, label=split, zorder=3)
                if chosen in x:
                    k = x.index(chosen)
                    ax.plot(chosen, y[k], marker="o", markersize=7.5, markerfacecolor="none",
                            markeredgecolor=INK, markeredgewidth=1.0, zorder=4)
            ax.set_xticks(xs)
            ax.set_xlim(min(xs) - 0.4, max(xs) + 0.4)
            ax.set_title(LABEL[key].replace("End-to-end linking F1", "Linking F1 (end-to-end)"), loc="left")
            ax.set_xlabel("training epochs")
            ax.grid(axis="x", visible=False)
        if allv:
            lo, hi = min(allv), max(allv)
            axes[0].set_ylim(lo - 0.5, hi + 0.5)
        axes[0].set_ylabel("score (%)")
        h = [plt.Line2D([], [], color=split_color[s], linewidth=1.6, marker="o", markersize=3.5)
             for s in ("dev", "test")]
        h.append(plt.Line2D([], [], linestyle="none", marker="o", markersize=7.5, markerfacecolor="none",
                            markeredgecolor=INK))
        fig.legend(h, ["dev", "test", f"released ({chosen} epochs)"], loc="outside lower center", ncol=3,
                   frameon=False)
        fig.savefig(out / f"epochs_paper.{fmt}")
        plt.close(fig)
    print(f"-> {out / f'epochs_paper.{fmt}'} (pipeline, epochs {', '.join(map(str, xs))})")


def plot_heldout(plt, runs, out, fmt, regular_tmpl, heldout_tmpl):
    sizes = sorted({size_of(k[0]) for k in runs if k[3] in ("in", "out") and "heldout" in k[0]})
    if not sizes:
        print("heldout: no in/out-of-domain runs of held-out models found; skipped")
        return
    parts = [p for p in ("independent", "pipeline") if any(k[1] == p and k[3] in ("in", "out") for k in runs)]
    ncol = max(len(SHOW[p]) for p in parts)
    fig, axes = plt.subplots(len(parts), ncol, figsize=(2.7 * ncol, 2.5 * len(parts) + 0.6), squeeze=False,
                             layout="constrained")
    kinds = [("all domains", regular_tmpl, SERIES[0]), ("held-out model", heldout_tmpl, SERIES[1])]
    groups = [(f"{s:g}B", side) for s in sizes for side in ("in", "out")]
    w = 0.38
    for i, part in enumerate(parts):
        for j, key in enumerate(SHOW[part]):
            ax = axes[i][j]
            for g, (size, side) in enumerate(groups):
                for t, (_, tmpl, color) in enumerate(kinds):
                    m = tmpl.format(size=size)
                    v = runs.get((m, part, "test", side), {}).get(key)
                    x = g + (t - 0.5) * w
                    if v is None:
                        ax.text(x, 2, "n/a", ha="center", fontsize=6, color=INK2, rotation=90)
                        continue
                    ax.bar(x, 100 * v, width=w, color=color, edgecolor="white", linewidth=1)
                    ax.text(x, 100 * v + 1.5, f"{100 * v:.0f}", ha="center", fontsize=6.5, color=INK)
            ax.set_xticks(range(len(groups)), [f"{s}\n{'in' if d == 'in' else 'out'}" for s, d in groups])
            for g in range(1, len(sizes)):   # separate the model sizes
                ax.axvline(2 * g - 0.5, color=GRID, linewidth=1)
            ax.set_ylim(0, 108)
            ax.grid(axis="x", visible=False)
            ax.set_title(LABEL[key], loc="left")
            if j == 0:
                ax.set_ylabel(PART_LABEL[part], fontweight="bold")
        for j in range(len(SHOW[part]), ncol):
            axes[i][j].axis("off")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in kinds]
    fig.legend(h, ["trained on all domains", "trained without Film, MusicalWork, Scientist"],
               loc="outside lower center", ncol=2)
    fig.suptitle("Test set: in = the 16 seen domains, out = Film, MusicalWork, Scientist (scores in %)",
                 fontweight="bold")
    fig.savefig(out / f"heldout.{fmt}")
    plt.close(fig)
    print(f"-> {out / f'heldout.{fmt}'} (sizes {', '.join(f'{s:g}B' for s in sizes)})")


DEFAULT_EPOCHS = ",".join(
    ["1=Qwen3-8B-GO-KGC-sft-joint-epoch1", "2=Qwen3-8B-GO-KGC-sft-joint-plus1-epoch1"]
    + [f"{2 + n}=Qwen3-8B-GO-KGC-sft-joint-plus1-cont-epoch{n}" for n in range(1, 6)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder searched for scores.json (default results)")
    ap.add_argument("--out", default="figures", help="where the figures and tables go (default figures)")
    ap.add_argument("--format", default="png", help="png, pdf or svg (default png)")
    ap.add_argument("--epochs", default=DEFAULT_EPOCHS,
                    help="the epoch series: '<total epochs>=<model>,...' (default: the 8B run)")
    ap.add_argument("--regular", default="Qwen3-{size}-GO-KGC-sft-joint-epoch1",
                    help="name of the model trained on all domains, with {size}")
    ap.add_argument("--heldout", default="Qwen3-{size}-GO-KGC-sft-joint-heldout-webnlg2020-epoch1",
                    help="name of the held-out model, with {size}")
    ap.add_argument("--exclude", default=r"plus1",
                    help="regex of models left out of models_test (default: the epoch runs, shown in epochs)")
    ap.add_argument("--no_plots", action="store_true", help="only write summary.csv and summary.md")
    ap.add_argument("--chosen_epoch", type=int, default=4,
                    help="the released model's number of epochs, marked in epochs_paper (default 4)")
    a = ap.parse_args()

    runs = collect(a.results)
    if not runs:
        sys.exit(f"no scores.json with known settings under {a.results}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_tables(runs, out)
    if a.no_plots:
        return
    try:
        import matplotlib
    except ImportError:
        sys.exit(f"tables written to {out}/; the figures need matplotlib: pip install -e \".[eval]\" "
                 "(or pip install matplotlib), or use --no_plots")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    plot_models(plt, runs, out, a.format, a.exclude)
    plot_epochs(plt, runs, out, a.format, parse_epochs(a.epochs))
    plot_epochs_paper(plt, runs, out, a.format, parse_epochs(a.epochs), a.chosen_epoch)
    plot_heldout(plt, runs, out, a.format, a.regular, a.heldout)


if __name__ == "__main__":
    main()