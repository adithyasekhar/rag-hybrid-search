"""Render results/scifact.png and results/handbook.png from the evaluation JSON files."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": GRID})


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbars(ax, labels, values, colors, fmt="{:.3f}", xmax=None):
    """Thin horizontal bars with rounded data-ends and a value label at each end."""
    y = list(range(len(labels)))[::-1]
    h = 0.56
    for yi, v, c in zip(y, values, colors):
        ax.add_patch(FancyBboxPatch((0, yi - h / 2), v, h, boxstyle="round,pad=0,rounding_size=0.004",
                                    mutation_aspect=40, linewidth=0, facecolor=c))
        ax.text(v + (xmax or 1) * 0.01, yi, fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlim(0, xmax or max(values) * 1.15)
    style(ax)


def scifact():
    d = json.loads((R / "scifact.json").read_text(encoding="utf-8"))
    rows = sorted(d["results"], key=lambda r: r["ndcg@10"])[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(rows) + 1.4))
    best = max(r["ndcg@10"] for r in rows)
    short = lambda n: n.replace("databricks-gte-large-en", "GTE").replace("Hybrid: BM25 + GTE (RRF)", "Hybrid (RRF)")
    hbars(ax, [short(r["system"]) for r in rows], [r["ndcg@10"] for r in rows],
          [BLUE if r["ndcg@10"] == best else "#84b9f3" for r in rows], xmax=0.85)
    ax.set_xlabel("nDCG@10 (higher is better)")
    ax.set_title(f"BEIR SciFact retrieval ({d['queries']} queries, {d['docs']:,} abstracts)",
                 loc="left", fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(R / "scifact.png", dpi=160)


def handbook():
    v1 = json.loads((R / "handbook_eval_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((R / "handbook_eval.json").read_text(encoding="utf-8"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})

    names = {"bm25": "BM25", "dense": "Dense (GTE)", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}
    vals = [v2["retrieval"][m]["hit@1"] for m in names]
    hbars(a, list(names.values()), vals, ["#84b9f3"] * 3 + [BLUE], fmt="{:.0%}", xmax=1.0)
    a.set_xlabel("Source passage ranked first (hit@1)")
    a.set_title("Handbook retrieval: 60 questions", loc="left", fontsize=11, pad=10)
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))

    runs = [("Before: uncited\nsentences dropped", v1), ("After: citation\nrepair", v2)]
    cats = [("correct", "Correct", BLUE), ("partial", "Partly correct", ORANGE), ("incorrect", "Incorrect", AQUA)]
    y = [1, 0]
    for yi, (label, run) in zip(y, runs):
        rows = [r for r in run["rows"] if r["answerable"]]
        left = 0.0
        for key, name, color in cats:
            share = sum(r.get("grade") == key for r in rows) / len(rows)
            if share:
                b.barh(yi, share - 0.004, left=left, height=0.5, color=color, linewidth=0)
                if share >= 0.06:
                    b.text(left + share / 2, yi, f"{share:.0%}", ha="center", va="center", fontsize=9,
                           color="white" if key == "correct" else INK)
                elif key == "incorrect":  # too thin to hold a label: put it just past the bar's end
                    b.text(1.01, yi, f"{share:.0%}", ha="left", va="center", fontsize=9, color=INK)
            left += share
    b.set_yticks(y, [r[0] for r in runs])
    b.set_xlim(0, 1.06)
    b.set_xticks([0, .2, .4, .6, .8, 1])
    b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    b.set_xlabel("Share of 60 answerable questions (judge-graded)")
    b.set_title("Answer quality", loc="left", fontsize=11, pad=10)
    b.legend(handles=[matplotlib.patches.Patch(color=c, label=n) for _, n, c in cats], frameon=False, ncol=3,
             loc="lower left", bbox_to_anchor=(0, -0.38), fontsize=9)
    style(b)
    fig.tight_layout()
    fig.savefig(R / "handbook.png", dpi=160)


if __name__ == "__main__":
    if (R / "scifact.json").exists():
        scifact()
    if (R / "handbook_eval_v1.json").exists() and (R / "handbook_eval.json").exists():
        handbook()
    print("charts written")
