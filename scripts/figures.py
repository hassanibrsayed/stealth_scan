#!/usr/bin/env python3
"""Paper figures from res_hard2.csv, res_tuned_v3_cross.csv, perm_importance.csv (+ RF confusion matrix)."""
import numpy as np, pandas as pd, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
warnings.filterwarnings("ignore")

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e5e4e0", "#ffffff"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]       # validated categorical order, light surface
MARK = ["o", "s", "^", "D", "v"]
MODELS = ["DT", "RF", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]
COL = dict(zip(MODELS, CAT)); MK = dict(zip(MODELS, MARK))
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f7fc", "#2a78d6", "#0f3d77"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})

res = pd.read_csv("res_v3.csv"); cross = pd.read_csv("res_tuned_v3_cross.csv")
perm = pd.read_csv("perm_importance.csv")


def clean(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID if grid else INK2)


# ---------- Fig 1: testbed + pipeline ----------
fig, ax = plt.subplots(figsize=(7.6, 3.2)); ax.axis("off"); ax.set_xlim(-3, 103); ax.set_ylim(-2, 46)


def box(x, y, w, h, title, sub, fc="#f3f7fc", ec="#2a78d6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax.text(x + w / 2, y + (h - 3.0) / 2 - 0.5, sub, ha="center", va="center", fontsize=6.3, color=INK2, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1.1))


box(0, 27, 24, 15, "Attacker (Kali)", "Nmap: SYN, FIN, NULL, XMAS,\ndecoy, connect, slow,\nfragmented, padded", "#fdf1ec", "#eb6834")
box(0, 4, 24, 15, "Benign clients", "web, SSH, ping, health checks,\nreconnection, closed-port\nprobes", "#eef8f4", "#1baf7a")
box(33, 15, 19, 15, "Target host", "Apache, OpenSSH\ntcpdump on eth0", "#f3f7fc", "#2a78d6")
box(58, 15, 19, 15, "IP reassembly", "defragmentation,\n30 s windows per\nsource address", "#f3f7fc", "#2a78d6")
box(82, 15, 18, 15, "22 features", "19 without reply\nfeatures: flags, ports,\ntiming, size, sources", "#f3f7fc", "#2a78d6")
box(58, -1, 42, 10, "Evaluation", "grouped 5-fold CV x 3 seeds, ablations,\ncross-condition test", "#f6f6f4", INK2)
arrow(24.6, 33, 32.6, 26); arrow(24.6, 13, 32.6, 19); arrow(52.6, 22.5, 57.6, 22.5); arrow(77.6, 22.5, 81.6, 22.5); arrow(91, 14.4, 85, 9.6)
ax.text(12, 43.6, "isolated internal network 10.0.10.0/24", fontsize=7, color=INK2, ha="left")
plt.savefig("fig1_testbed_pipeline.png", dpi=300, bbox_inches="tight"); plt.close()

# ---------- Fig 2: in-distribution performance (dot plot, small multiples) ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
for ax, fs, title in ((axes[0], "no_rep", "Without reply features"), (axes[1], "no_rep_no_src", "Also without source concurrency")):
    g = res[res.fset == fs].groupby("model")["macro_f1"].agg(["mean", "std"]).reindex(MODELS)
    for i, m in enumerate(MODELS):
        ax.errorbar(g.loc[m, "mean"], i, xerr=g.loc[m, "std"], fmt=MK[m], color=COL[m], ms=7, mec=SURF, mew=1.2, lw=1.6, capsize=3)
        ax.text(g.loc[m, "mean"], i - 0.32, f"{g.loc[m, 'mean']:.3f}", ha="center", fontsize=7.5, color=INK)
    ax.set_title(title, fontsize=9, loc="left", color=INK); ax.set_xlabel("Macro-F1 (mean +/- std, 15 splits)")
    ax.set_ylim(len(MODELS) - 0.4, -0.7); clean(ax)
axes[0].set_yticks(range(len(MODELS))); axes[0].set_yticklabels(MODELS)
axes[0].set_xlim(0.978, 1.009); axes[1].set_xlim(0.87, 0.98)
axes[0].set_xticks([0.98, 0.99, 1.00]); axes[1].set_xticks([0.88, 0.92, 0.96])
plt.tight_layout(); plt.savefig("fig2_in_distribution.png", dpi=300); plt.close()

# ---------- Fig 3: cross-condition (macro-F1 bars + recall heatmap) ----------
cm = cross.groupby("model").mean(numeric_only=True).reindex(MODELS)
order = cm["macro_f1"].sort_values(ascending=False).index.tolist()
conds = [c for c in ["T1", "T2", "T5", "T6", "T7", "T8", "T9"] if f"recall_{c}" in cm.columns]
desc = {"T1": "T1", "T2": "T2", "T5": "T5\n2 s", "T6": "T6\n10 s", "T7": "T7\n20 s", "T8": "T8\nfrag.", "T9": "T9\npad+TTL"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1, 1.7]})
y = np.arange(len(order))
a1.barh(y, cm.loc[order, "macro_f1"], color="#2a78d6", height=0.55)
for i, m in enumerate(order): a1.text(cm.loc[m, "macro_f1"] + 0.015, i, f"{cm.loc[m, 'macro_f1']:.3f}", va="center", fontsize=8)
a1.set_yticks(y); a1.set_yticklabels(order); a1.invert_yaxis(); a1.set_xlim(0, 1)
a1.set_xlabel("Cross-condition macro-F1"); clean(a1)
H = cm.loc[order, [f"recall_{c}" for c in conds]].values
im = a2.imshow(H, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
a2.set_xticks(range(len(conds))); a2.set_xticklabels([desc[c] for c in conds], fontsize=7.2)
a2.set_yticks(range(len(order))); a2.set_yticklabels([]); a2.tick_params(length=0)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        a2.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if H[i, j] > 0.55 else INK)
for s in a2.spines.values(): s.set_visible(False)
a2.set_title("Scan recall on conditions unseen in training", fontsize=8.5, loc="left", color=INK)
plt.tight_layout(); plt.savefig("fig3_cross_condition.png", dpi=300); plt.close()

# ---------- Fig 4: permutation importance by feature group ----------
g = perm[(perm.kind == "group") & (perm["class"] == "ALL")].pivot(index="name", columns="model", values="drop")
g = g.loc[g["RF"].sort_values(ascending=False).index]
pm = ["RF", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]
fig, ax = plt.subplots(figsize=(6.6, 3.0)); h = 0.26; yy = np.arange(len(g))
for k, m in enumerate(pm):
    ax.barh(yy + (k - 1) * h, g[m], height=h - 0.03, color=COL[m], label=m)
    for i, v in enumerate(g[m]):
        if v > 0.02: ax.text(v + 0.01, i + (k - 1) * h, f"{v:.2f}", va="center", fontsize=7)
ax.set_yticks(yy); ax.set_yticklabels(g.index); ax.invert_yaxis(); ax.set_xlabel("Drop in macro-F1 when the group is shuffled")
ax.legend(frameon=False, fontsize=8, loc="lower right"); clean(ax)
plt.tight_layout(); plt.savefig("fig4_perm_importance.png", dpi=300); plt.close()

# ---------- Fig 5: RF confusion matrix (grouped CV, seed 0) ----------
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in ("main_W30.csv", "extra_W30.csv", "hard_W30.csv", "hard_b_W30.csv")], ignore_index=True)
df["label"] = df["label"].replace({"BUSY": "NORMAL"})
cls = ["SYN", "FIN", "NULL", "XMAS", "DECOY", "CONNECT", "NORMAL"]; ci = {c: i for i, c in enumerate(cls)}
yv = df.label.map(ci).values; gp = df.group.values
feats = [c for c in df.columns if c not in ("label", "timing", "group") and not c.startswith("rep_")]
X = np.log1p(df[feats].clip(lower=0).values.astype("float32")); pred = np.zeros(len(df), int)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, yv, gp):
    sc = StandardScaler().fit(X[tr])
    m = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(sc.transform(X[tr]), yv[tr], sample_weight=compute_sample_weight("balanced", yv[tr]))
    pred[te] = m.predict(sc.transform(X[te]))
C = confusion_matrix(yv, pred, labels=range(len(cls))); Cn = C / C.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.imshow(Cn, cmap=SEQ, vmin=0, vmax=1)
ax.set_xticks(range(len(cls))); ax.set_xticklabels(cls, rotation=40, ha="right"); ax.set_yticks(range(len(cls))); ax.set_yticklabels(cls)
for i in range(len(cls)):
    for j in range(len(cls)):
        if C[i, j]: ax.text(j, i, f"{C[i, j]}", ha="center", va="center", fontsize=8, color="white" if Cn[i, j] > 0.55 else INK)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig("fig5_rf_confusion.png", dpi=300); plt.close()
print("RF confusion (rows true):"); print(pd.DataFrame(C, index=cls, columns=cls).to_string())
print("done")
