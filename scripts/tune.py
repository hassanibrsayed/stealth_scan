#!/usr/bin/env python3
"""Equal-effort tuning of all models.
Every model gets a small hyper-parameter grid, selected by inner 3-fold capture-grouped CV on the TRAINING part only.
Part A: cross-condition test (train T3/T4 + half of NORMAL/CONNECT captures; test on everything else), 3 seeds.
Part B: nested grouped CV within distribution (outer 5 folds, seed 0).
usage: python3 tune.py main_W30.csv extra_W30.csv hard_W30.csv --out res_tuned.csv [--quick]
"""
import sys, itertools, warnings, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings("ignore")
import tensorflow as tf
from tensorflow.keras import layers as L

argv = sys.argv[1:]
QUICK = "--quick" in argv
OUT = argv[argv.index("--out") + 1] if "--out" in argv else "res_tuned.csv"
files = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--out")]
SEEDS = [0] if QUICK else [0, 1, 2]
EPOCHS = 8 if QUICK else 30

df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files], ignore_index=True)
df["label"] = df["label"].replace({"BUSY": "NORMAL"})
classes = sorted(df["label"].unique()); cidx = {c: i for i, c in enumerate(classes)}
y = df["label"].map(cidx).values; groups = df["group"].values; timing = df["timing"].values
lab = df["label"].values; normal_id = cidx["NORMAL"]
TIMED = {"SYN", "FIN", "NULL", "XMAS", "DECOY"}
TIMINGS = sorted(t for t in df["timing"].dropna().unique() if str(t).startswith("T"))
feats = [c for c in df.columns if c not in ("label", "timing", "group") and not c.startswith("rep_")]
X = np.log1p(df[feats].clip(lower=0).values.astype("float32"))
NC = len(classes)


def keras_model(nf, attn, cfg, seed):
    tf.keras.utils.set_random_seed(seed)
    f1, f2, u, dr = cfg
    i = L.Input((nf, 1))
    x = L.Conv1D(f1, 3, padding="same", activation="relu")(i); x = L.BatchNormalization()(x); x = L.Dropout(dr)(x)
    x = L.Conv1D(f2, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
    x = L.Bidirectional(L.LSTM(u, return_sequences=True))(x)
    if attn:
        a = L.MultiHeadAttention(num_heads=2, key_dim=16)(x, x); x = L.LayerNormalization()(x + a); x = L.GlobalAveragePooling1D()(x)
    else:
        x = L.Bidirectional(L.LSTM(u // 2))(x)
    x = L.Dense(64, activation="relu")(x); x = L.Dropout(dr)(x)
    m = tf.keras.Model(i, L.Dense(NC, activation="softmax")(x)); m.compile("adam", "sparse_categorical_crossentropy")
    return m


GRIDS = {
    "DT": [dict(d=d, l=l) for d in (None, 5, 10) for l in (1, 5)],
    "RF": [dict(d=d, l=l, mf=mf) for d in (None, 10) for l in (1, 3) for mf in ("sqrt", 0.5)],
    "MLP": [dict(h=h, a=a) for h in ((64,), (128, 64), (256, 128)) for a in (1e-4, 1e-2)],
    "CNN-BiLSTM": [dict(c=c) for c in ((16, 32, 32, 0.2), (16, 32, 32, 0.4), (32, 64, 64, 0.2), (32, 64, 64, 0.4))],
    "CNN-BiLSTM-Attn": [dict(c=c) for c in ((16, 32, 32, 0.2), (16, 32, 32, 0.4), (32, 64, 64, 0.2), (32, 64, 64, 0.4))],
}
if QUICK:
    GRIDS = {k: v[:2] for k, v in GRIDS.items()}
MODELS = list(GRIDS)


def fit_predict(name, cfg, Xtr, ytr, Xte, seed):
    sw = compute_sample_weight("balanced", ytr)
    if name == "DT":
        m = DecisionTreeClassifier(max_depth=cfg["d"], min_samples_leaf=cfg["l"], random_state=seed).fit(Xtr, ytr, sample_weight=sw)
    elif name == "RF":
        m = RandomForestClassifier(300, max_depth=cfg["d"], min_samples_leaf=cfg["l"], max_features=cfg["mf"], random_state=seed, n_jobs=-1).fit(Xtr, ytr, sample_weight=sw)
    elif name == "MLP":
        m = MLPClassifier(cfg["h"], alpha=cfg["a"], max_iter=300, random_state=seed).fit(Xtr, ytr)
    else:
        m = keras_model(Xtr.shape[1], name.endswith("Attn"), cfg["c"], seed)
        m.fit(Xtr[..., None], ytr, sample_weight=sw, epochs=EPOCHS, batch_size=64, verbose=0)
        return m.predict(Xte[..., None], verbose=0).argmax(1)
    return m.predict(Xte)


def select(name, Xtr, ytr, gtr, seed):
    """inner grouped 3-fold CV on the training part -> best config by macro-F1"""
    best, bs = None, -1
    for cfg in GRIDS[name]:
        sc_ = []
        try:
            splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
        except Exception:
            splits = []
        for a, b in splits:
            s = StandardScaler().fit(Xtr[a])
            p = fit_predict(name, cfg, s.transform(Xtr[a]), ytr[a], s.transform(Xtr[b]), seed)
            sc_.append(f1_score(ytr[b], p, labels=np.unique(ytr[b]), average="macro", zero_division=0))
        v = float(np.mean(sc_)) if sc_ else 0.0
        if v > bs: best, bs = cfg, v
    return best if best is not None else GRIDS[name][0], bs


t0 = time.time()
# ---------------- Part A: cross-condition ----------------
TRAIN_T = {"T3", "T4"}; is_timed = np.isin(lab, list(TIMED)); rowsA = []
for seed in SEEDS:
    rng = np.random.RandomState(seed); ug = np.unique(groups[~is_timed]); rng.shuffle(ug); gtr = set(ug[: len(ug) // 2])
    in_tr = np.where(is_timed, np.isin(timing, list(TRAIN_T)), np.isin(groups, list(gtr)))
    tr, te = np.where(in_tr)[0], np.where(~in_tr)[0]
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    for name in MODELS:
        cfg, cvs = select(name, X[tr], y[tr], groups[tr], seed)
        pred = fit_predict(name, cfg, Xtr, y[tr], Xte, seed)
        r = dict(part="cross", model=name, seed=seed, cfg=str(cfg), inner_cv=cvs,
                 macro_f1=f1_score(y[te], pred, labels=np.unique(y[te]), average="macro", zero_division=0))
        for T in TIMINGS:
            mk = (timing[te] == T) & np.isin(lab[te], list(TIMED | {"CONNECT"}))
            if mk.any() and T not in TRAIN_T: r["recall_" + T] = float((pred[mk] == y[te][mk]).mean())
        rowsA.append(r); print(f"[A] seed={seed} {name} cfg={cfg} inner={cvs:.3f} F1={r['macro_f1']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rowsA).to_csv(OUT.replace(".csv", "_cross.csv"), index=False)

# ---------------- Part B: nested grouped CV ----------------
rowsB = []
skf = StratifiedGroupKFold(5, shuffle=True, random_state=0)
for fold, (tr, te) in enumerate(skf.split(X, y, groups)):
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    for name in MODELS:
        cfg, cvs = select(name, X[tr], y[tr], groups[tr], 0)
        pred = fit_predict(name, cfg, Xtr, y[tr], Xte, 0)
        rowsB.append(dict(part="nested", model=name, fold=fold, cfg=str(cfg), inner_cv=cvs,
                          macro_f1=f1_score(y[te], pred, labels=np.unique(y[te]), average="macro", zero_division=0)))
        print(f"[B] fold={fold} {name} cfg={cfg} F1={rowsB[-1]['macro_f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rowsB).to_csv(OUT.replace(".csv", "_nested.csv"), index=False)

A = pd.DataFrame(rowsA); B = pd.DataFrame(rowsB)
print("\n=== A: cross-condition, tuned (mean of seeds) ==="); print(A.groupby("model").mean(numeric_only=True).drop(columns=["seed"]).round(3).to_string())
print("\n=== B: nested CV macro-F1 (seed 0, 5 folds) ==="); print(B.groupby("model")["macro_f1"].agg(["mean", "std"]).round(4).to_string())
print("DONE", flush=True)
