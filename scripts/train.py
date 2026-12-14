#!/usr/bin/env python3
"""Stealth-scan detection: capture-grouped CV + ablation + baselines.

usage:  python train.py windows_W30.csv [extra_W30.csv ...] [--quick] [--out results.csv]

* Splits are StratifiedGroupKFold on `group` (= one PCAP capture), so windows of the same
  capture never appear in both train and test.
* Feature-set ablation: all | no_rep (drop target-reply features) | no_rep_no_src
  (also drop n_src_concurrent -> shows how much DECOY depends on it).
* Models: DT, RF, MLP, CNN-BiLSTM, CNN-BiLSTM-Attn (the Keras ones only if TensorFlow exists).
"""
import sys, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
argv = sys.argv[1:]
QUICK = "--quick" in argv
OUT = "results.csv"
if "--out" in argv:
    OUT = argv[argv.index("--out") + 1]
files = [a for i, a in enumerate(argv)
         if not a.startswith("--") and (i == 0 or argv[i - 1] != "--out")]
SEEDS = [0] if QUICK else [0, 1, 2]
EPOCHS = 5 if QUICK else 30
N_SPLITS = 5

# keep_default_na=False: the scan label "NULL" must not be parsed as a missing value
df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files], ignore_index=True)
df["label"] = df["label"].replace({"BUSY": "NORMAL"})   # busy-but-benign traffic is NORMAL
classes = sorted(df["label"].unique())
cidx = {c: i for i, c in enumerate(classes)}
y = df["label"].map(cidx).values
groups = df["group"].values
timing = df["timing"].values
normal_id = cidx.get("NORMAL", -1)
TIMINGS = sorted(t for t in df["timing"].dropna().unique() if str(t).startswith("T"))
TIMED = {"SYN", "FIN", "NULL", "XMAS", "DECOY"}      # classes that carry a timing / scan option label
print("windows:", len(df), "| classes:", classes)
print(df["label"].value_counts().to_string())

META = ["label", "timing", "group"]
ALL = [c for c in df.columns if c not in META]
REP = [c for c in ALL if c.startswith("rep_")]
FSETS = {
    "all": ALL,
    "no_rep": [c for c in ALL if c not in REP],
    "no_rep_no_src": [c for c in ALL if c not in REP and c != "n_src_concurrent"],
}

try:
    import tensorflow as tf
    from tensorflow.keras import layers as L
    HAVE_TF = True
except Exception:
    HAVE_TF = False
    print("TensorFlow not found -> skipping CNN-BiLSTM models")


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
    m = tf.keras.Model(i, o)
    m.compile("adam", "sparse_categorical_crossentropy")
    return m


def fit_predict(name, Xtr, ytr, sw, Xte, seed, n_cls):
    if name == "DT":
        m = DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr, sample_weight=sw)
    elif name == "RF":
        m = RandomForestClassifier(300, random_state=seed, n_jobs=-1).fit(Xtr, ytr, sample_weight=sw)
    elif name == "MLP":
        m = MLPClassifier((128, 64), max_iter=300, random_state=seed).fit(Xtr, ytr)
    else:
        m = build_keras(Xtr.shape[1], n_cls, name.endswith("Attn"), seed)
        m.fit(Xtr[..., None], ytr, sample_weight=sw, epochs=EPOCHS, batch_size=64, verbose=0)
        return m.predict(Xte[..., None], verbose=0).argmax(1)
    return m.predict(Xte)


MODELS = ["DT", "RF", "MLP"] + (["CNN-BiLSTM", "CNN-BiLSTM-Attn"] if HAVE_TF else [])
rows = []
for fname, cols in FSETS.items():
    X = np.log1p(df[cols].clip(lower=0).values.astype("float32"))
    for seed in SEEDS:
        skf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y, groups)):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            sw = compute_sample_weight("balanced", y[tr])
            for mname in MODELS:
                pred = fit_predict(mname, Xtr, y[tr], sw, Xte, seed, len(classes))
                present = np.unique(y[te])
                r = dict(fset=fname, model=mname, seed=seed, fold=fold,
                         macro_f1=f1_score(y[te], pred, labels=present, average="macro", zero_division=0),
                         acc=accuracy_score(y[te], pred))
                pc = f1_score(y[te], pred, labels=list(range(len(classes))), average=None, zero_division=0)
                for c, v in zip(classes, pc):
                    r["f1_" + c] = v if cidx[c] in present else np.nan
                for T in TIMINGS:                         # recall on scans, by timing template
                    mk = (timing[te] == T) & (y[te] != normal_id)
                    r["recall_" + T] = float((pred[mk] == y[te][mk]).mean()) if mk.any() else np.nan
                rows.append(r)
            print(f"done fset={fname} seed={seed} fold={fold}", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print("\n=== macro-F1 / accuracy (mean +- std over seeds x folds) ===")
g = res.groupby(["fset", "model"])[["macro_f1", "acc"]].agg(["mean", "std"]).round(4)
print(g.to_string())
print("\n=== per-class F1 (fset=no_rep) ===")
pcols = [c for c in res.columns if c.startswith("f1_")]
print(res[res.fset == "no_rep"].groupby("model")[pcols].mean().round(3).to_string())
print("\n=== recall on scans by timing (fset=no_rep) ===")
tcols = [c for c in res.columns if c.startswith("recall_")]
print(res[res.fset == "no_rep"].groupby("model")[tcols].mean().round(3).to_string())

try:
    from scipy.stats import wilcoxon
    p = res[res.fset == "no_rep"].pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")
    print("\n=== paired Wilcoxon on macro-F1 (fset=no_rep, pairs = seed x fold) ===")
    for a, b in [("CNN-BiLSTM-Attn", "RF"), ("CNN-BiLSTM-Attn", "CNN-BiLSTM"), ("RF", "DT")]:
        if a in p and b in p:
            d = (p[a] - p[b]).dropna()
            if len(d) > 1 and np.any(d != 0):
                print(f"{a} vs {b}: mean diff {d.mean():+.4f}, p={wilcoxon(d).pvalue:.3g}, n={len(d)}")
except Exception as e:
    print("wilcoxon skipped:", e)
print("saved ->", OUT)

# ---- cross-condition: train on fast scans (T3,T4), test on every other condition ----
TRAIN_T = {"T3", "T4"}
print("\n=== cross-condition (fset=no_rep): train on", sorted(TRAIN_T), "scans; test on all other timings/options ===")
cols = FSETS["no_rep"]
Xc = np.log1p(df[cols].clip(lower=0).values.astype("float32"))
lab = df["label"].values
is_timed = np.isin(lab, list(TIMED))
rows2 = []
for seed in SEEDS:
    rng = np.random.RandomState(seed)
    ug = np.unique(groups[~is_timed]); rng.shuffle(ug)
    gtr = set(ug[: len(ug) // 2])                    # half of NORMAL/CONNECT captures -> train
    in_tr = np.where(is_timed, np.isin(timing, list(TRAIN_T)), np.isin(groups, list(gtr)))
    tr, te = np.where(in_tr)[0], np.where(~in_tr)[0]
    if len(te) == 0 or len(np.unique(y[tr])) < 2:
        print("cross-condition skipped (no test windows)"); break
    sc = StandardScaler().fit(Xc[tr]); Xtr, Xte = sc.transform(Xc[tr]), sc.transform(Xc[te])
    sw = compute_sample_weight("balanced", y[tr])
    for mname in MODELS:
        pred = fit_predict(mname, Xtr, y[tr], sw, Xte, seed, len(classes))
        r = dict(model=mname, seed=seed, n_train=len(tr), n_test=len(te),
                 macro_f1=f1_score(y[te], pred, labels=np.unique(y[te]), average="macro", zero_division=0))
        for T in TIMINGS:
            mk = (timing[te] == T) & np.isin(lab[te], list(TIMED | {"CONNECT"}))
            if mk.any() and T not in TRAIN_T:
                r["recall_" + T] = float((pred[mk] == y[te][mk]).mean())
        rows2.append(r)
if rows2:
    cr = pd.DataFrame(rows2); cr.to_csv(OUT.replace(".csv", "_cross.csv"), index=False)
    print(cr.groupby("model").mean(numeric_only=True).drop(columns=["seed"]).round(3).to_string())
