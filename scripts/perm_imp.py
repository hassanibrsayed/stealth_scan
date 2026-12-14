#!/usr/bin/env python3
"""Permutation importance on held-out folds (capture-grouped CV), feature set 'no_rep'.

For every test fold, each feature (and each feature group) is shuffled across the test windows
N_REP times and the drop in macro-F1 (and in per-class F1) is recorded. Importance = mean drop.
Correlated features (e.g. syn / n_syn_only) share information, so single-feature importance
understates them; the group importance below is the more reliable number.

usage: python perm_imp.py main_W30.csv extra_W30.csv hard_W30.csv [--quick]
"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
argv = sys.argv[1:]
QUICK = "--quick" in argv
files = [a for a in argv if not a.startswith("--")]
N_REP = 3 if QUICK else 10
EPOCHS = 5 if QUICK else 30

df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files], ignore_index=True)
df["label"] = df["label"].replace({"BUSY": "NORMAL"})
classes = sorted(df["label"].unique()); cidx = {c: i for i, c in enumerate(classes)}
y = df["label"].map(cidx).values; groups = df["group"].values
feats = [c for c in df.columns if c not in ("label", "timing", "group") and not c.startswith("rep_")]
X = np.log1p(df[feats].clip(lower=0).values.astype("float32"))
print("windows", len(df), "features", len(feats), feats)

GROUPS = {
    "TCP flag counts": ["syn", "fin", "rst", "ack", "psh", "urg", "n_null", "n_xmas", "n_fin_only", "n_syn_only"],
    "Port diversity": ["n_dports", "n_sports", "ports_per_pkt"],
    "Inter-arrival / rate": ["mean_iat", "std_iat", "pkts_per_s"],
    "Packet size": ["avg_pkt_size"],
    "Packet count": ["n_pkts"],
    "Source concurrency": ["n_src_concurrent"],
}
GROUPS = {k: [f for f in v if f in feats] for k, v in GROUPS.items()}
GROUPS = {k: v for k, v in GROUPS.items() if v}

import tensorflow as tf
from tensorflow.keras import layers as L


def build_keras(n_feat, n_cls, attn, seed):
    tf.keras.utils.set_random_seed(seed)
    i = L.Input((n_feat, 1))
    x = L.Conv1D(32, 3, padding="same", activation="relu")(i)
    x = L.BatchNormalization()(x); x = L.Dropout(0.2)(x)
    x = L.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = L.BatchNormalization()(x)
    x = L.Bidirectional(L.LSTM(64, return_sequences=True))(x)
    if attn:
        a = L.MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
        x = L.LayerNormalization()(x + a)
        x = L.GlobalAveragePooling1D()(x)
    else:
        x = L.Bidirectional(L.LSTM(32))(x)
    x = L.Dense(64, activation="relu")(x); x = L.Dropout(0.2)(x)
    o = L.Dense(n_cls, activation="softmax")(x)
    m = tf.keras.Model(i, o); m.compile("adam", "sparse_categorical_crossentropy")
    return m


MODELS = {"RF": dict(seeds=[0, 1, 2]), "CNN-BiLSTM": dict(seeds=[0]), "CNN-BiLSTM-Attn": dict(seeds=[0])}
if QUICK:
    MODELS = {k: dict(seeds=[0]) for k in MODELS}
rng = np.random.RandomState(123)
rows = []          # (model, kind, name, class, drop)


def macro(yt, yp):
    return f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0)


def percls(yt, yp):
    return f1_score(yt, yp, labels=range(len(classes)), average=None, zero_division=0)


for mname, cfg in MODELS.items():
    for seed in cfg["seeds"]:
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y, groups)):
            sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            sw = compute_sample_weight("balanced", y[tr])
            if mname == "RF":
                m = RandomForestClassifier(300, random_state=seed, n_jobs=-1).fit(Xtr, y[tr], sample_weight=sw)
                predict = lambda A: m.predict(A)
            else:
                m = build_keras(Xtr.shape[1], len(classes), mname.endswith("Attn"), seed)
                m.fit(Xtr[..., None], y[tr], sample_weight=sw, epochs=EPOCHS, batch_size=64, verbose=0)
                predict = lambda A: m.predict(A[..., None], verbose=0, batch_size=512).argmax(1)
            yt = y[te]; base = predict(Xte); b_macro = macro(yt, base); b_cls = percls(yt, base)
            present = np.unique(yt)
            for kind, items in (("feature", {f: [f] for f in feats}), ("group", GROUPS)):
                for name, cols in items.items():
                    idx = [feats.index(c) for c in cols]
                    d_macro, d_cls = [], []
                    for _ in range(N_REP):
                        Xp = Xte.copy(); perm = rng.permutation(len(Xte))
                        Xp[:, idx] = Xte[perm][:, idx]
                        pp = predict(Xp)
                        d_macro.append(b_macro - macro(yt, pp)); d_cls.append(b_cls - percls(yt, pp))
                    rows.append((mname, kind, name, "ALL", float(np.mean(d_macro))))
                    dc = np.mean(d_cls, axis=0)
                    for c in present:
                        rows.append((mname, kind, name, classes[c], float(dc[c])))
            print(f"done {mname} seed={seed} fold={fold}", flush=True)

res = pd.DataFrame(rows, columns=["model", "kind", "name", "class", "drop"])
res.to_csv("perm_importance_raw.csv", index=False)
agg = res.groupby(["model", "kind", "name", "class"])["drop"].mean().reset_index()
agg.to_csv("perm_importance.csv", index=False)
pd.set_option("display.width", 220)
for kind in ("group", "feature"):
    print(f"\n=== overall macro-F1 drop when {kind} is shuffled (mean over folds/seeds) ===")
    t = agg[(agg["kind"] == kind) & (agg["class"] == "ALL")].pivot(index="name", columns="model", values="drop")
    print(t.sort_values("RF", ascending=False).round(4).to_string())
print("\n=== per-class F1 drop by feature group ===")
for mname in MODELS:
    t = agg[(agg["model"] == mname) & (agg["kind"] == "group") & (agg["class"] != "ALL")].pivot(index="name", columns="class", values="drop")
    print("\n", mname); print(t.round(3).to_string())

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = agg[(agg["kind"] == "group") & (agg["class"] == "ALL")].pivot(index="name", columns="model", values="drop")
    g = g.loc[g["RF"].sort_values().index]
    ax = g.plot.barh(figsize=(7.5, 3.8), width=0.8, color=["#2a6f97", "#c0792b", "#7a8f3f"][:g.shape[1]])
    ax.set_xlabel("Drop in macro-F1 when the feature group is shuffled"); ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.3); ax.set_axisbelow(True); plt.tight_layout()
    plt.savefig("fig_perm_importance_groups.png", dpi=200)
    print("saved fig_perm_importance_groups.png")
except Exception as e:
    print("figure skipped:", e)
print("saved perm_importance.csv")
