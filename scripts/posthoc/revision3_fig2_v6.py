#!/usr/bin/env python3
"""Fig. 2 for V6: same data (results/res_v3.csv) and style as scripts/figures.py, but the interval is the
minimum-maximum over the 15 capture-grouped splits, so that no interval extends beyond 1.0."""
import os, sys, warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e5e4e0", "#ffffff"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARK = ["o", "s", "^", "D", "v"]
MODELS = ["DT", "RF", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]
COL = dict(zip(MODELS, CAT)); MK = dict(zip(MODELS, MARK))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
res = pd.read_csv(os.path.join(ROOT, "results", "res_v3.csv"))


def clean(ax):
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, fs, title in ((axes[0], "no_rep", "Without reply features"), (axes[1], "no_rep_no_src", "Also without source concurrency")):
    g = res[res.fset == fs].groupby("model")["macro_f1"].agg(["mean", "min", "max", "count"]).reindex(MODELS)
    assert (g["count"] == 15).all(), g
    for i, m in enumerate(MODELS):
        ax.errorbar(g.loc[m, "mean"], i, xerr=[[g.loc[m, "mean"] - g.loc[m, "min"]], [g.loc[m, "max"] - g.loc[m, "mean"]]],
                    fmt=MK[m], color=COL[m], ms=7, mec=SURF, mew=1.2, lw=1.6, capsize=3)
        ax.text(g.loc[m, "mean"], i - 0.32, f"{g.loc[m, 'mean']:.3f}", ha="center", fontsize=7.5, color=INK)
    assert g["max"].max() <= 1.0 + 1e-12
    lo = g["min"].min(); pad = 0.003 if fs == "no_rep" else 0.01
    ax.set_xlim(lo - pad, 1.0 + (0.002 if fs == "no_rep" else 0.004))
    ax.set_title(title, fontsize=9, loc="left", color=INK); ax.set_xlabel("Macro-F1 (mean, min-max over 15 splits)")
    ax.set_ylim(len(MODELS) - 0.4, -0.7); clean(ax)
    print(fs, g.round(4).to_dict("index"))
axes[0].set_xticks([0.99, 0.995, 1.0]); axes[0].set_xticklabels(["0.990", "0.995", "1.000"]); axes[1].set_xticks([0.90, 0.94, 0.98])
axes[0].set_yticks(range(len(MODELS))); axes[0].set_yticklabels(MODELS)
plt.tight_layout()
out = os.path.join(ROOT, "figures", "v6", "fig2_in_distribution.png")
plt.savefig(out, dpi=300); print("saved", out)
