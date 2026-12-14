#!/usr/bin/env python3
"""Confirmation test on batch C. FROZEN before batch C was collected: do not edit after seeing batch-C data.
Train on the four earlier feature files only; test on batch C only.
usage: python3 eval_batchC.py batch_c_W30.csv [--train-dir DIR] [--out-prefix res_c]
"""
import sys, re, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings("ignore")
argv = sys.argv[1:]
opt = lambda k, v: argv[argv.index(k) + 1] if k in argv else v
TEST = argv[0]; TDIR = opt("--train-dir", "."); OUT = opt("--out-prefix", "res_c")
QUICK = "--quick" in argv          # smoke test only
SEEDS = [0] if QUICK else [0, 1, 2]; EPOCHS = 2 if QUICK else 30
SCANS = ["SYN", "FIN", "NULL", "XMAS", "DECOY", "CONNECT"]; TIMED = ["SYN", "FIN", "NULL", "XMAS", "DECOY"]


def read(f):
    d = pd.read_csv(f, keep_default_na=False, na_values=[""]); return d


train = pd.concat([read(f"{TDIR}/{f}") for f in ("main_W30.csv", "extra_W30.csv", "hard_W30.csv", "hard_b_W30.csv")], ignore_index=True)
test = read(TEST)
for d in (train, test): d["label"] = d["label"].replace({"BUSY": "NORMAL"})
if not QUICK:
    assert not set(train.group) & set(test.group), "test captures overlap the training captures"
m_ = test.group.str.extract(r"_n(\d+)r\d+$")[0]
test["ports"] = pd.to_numeric(m_)                       # NaN for benign captures
test["kind"] = np.where(test.label == "NORMAL", np.where(test.timing.astype(str).str.startswith("CR"), "benign_refused", "benign_mixed"), "scan")

BASE = [c for c in train.columns if c not in ("label", "timing", "group") and not c.startswith("rep_")]
RAT = ["syn", "fin", "rst", "ack", "psh", "urg", "n_null", "n_xmas", "n_fin_only", "n_syn_only", "n_sports"]


def scale_free(d):
    o = pd.DataFrame({"r_" + c: d[c] / d["n_pkts"] for c in RAT})
    for c in ("ports_per_pkt", "avg_pkt_size", "n_src_concurrent"): o[c] = d[c]
    return o


FEATS = {"count19": lambda d: d[BASE], "scalefree14": scale_free}


def rules(d):                                           # identical to rules.py
    n = d.n_pkts; f = lambda c: d[c] / n
    return np.select([d.n_src_concurrent > 3, f("n_null") > 0.5, f("n_xmas") > 0.5, f("n_fin_only") > 0.5, f("ack") > 0.5,
                      (f("syn") > 0.5) & (f("n_sports") > 0.5) & (d.avg_pkt_size > 66), f("syn") > 0.5],
                     ["DECOY", "NULL", "XMAS", "FIN", "NORMAL", "CONNECT", "SYN"], default="NORMAL")


def keras_fit_predict(attn, Xtr, ytr, sw, Xte, seed, classes):
    import tensorflow as tf
    from tensorflow.keras import layers as L
    tf.keras.utils.set_random_seed(seed)
    i = L.Input((Xtr.shape[1], 1))
    x = L.Conv1D(32, 3, padding="same", activation="relu")(i); x = L.BatchNormalization()(x); x = L.Dropout(0.2)(x)
    x = L.Conv1D(64, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
    x = L.Bidirectional(L.LSTM(64, return_sequences=True))(x)
    if attn:
        a = L.MultiHeadAttention(num_heads=2, key_dim=16)(x, x); x = L.LayerNormalization()(x + a); x = L.GlobalAveragePooling1D()(x)
    else:
        x = L.Bidirectional(L.LSTM(32))(x)
    x = L.Dense(64, activation="relu")(x); x = L.Dropout(0.2)(x)
    m = tf.keras.Model(i, L.Dense(len(classes), activation="softmax")(x)); m.compile("adam", "sparse_categorical_crossentropy")
    idx = np.searchsorted(classes, ytr)
    m.fit(Xtr[..., None], idx, sample_weight=sw, epochs=EPOCHS, batch_size=64, verbose=0)
    return classes[m.predict(Xte[..., None], verbose=0).argmax(1)]


def fit_predict(name, Xtr, ytr, Xte, seed):
    sw = compute_sample_weight("balanced", ytr)
    if name == "DT": return DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr, sample_weight=sw).predict(Xte)
    if name == "RF": return RandomForestClassifier(300, random_state=seed, n_jobs=-1).fit(Xtr, ytr, sample_weight=sw).predict(Xte)
    if name == "MLP": return MLPClassifier((128, 64), max_iter=300, random_state=seed).fit(Xtr, ytr).predict(Xte)
    classes = np.unique(ytr)
    return keras_fit_predict(name.endswith("Attn"), Xtr, ytr, sw, Xte, seed, classes)


rows, cells = [], []


def score(method, feats, regime, seed, pred):
    y = test.label.values.astype(str); pred = np.asarray(pred).astype(str)
    b = lambda k: (test.kind == k).values
    r = dict(method=method, features=feats, train=regime, seed=seed,
             macro_f1=f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0),
             scan_recall=float((pred[y != "NORMAL"] == y[y != "NORMAL"]).mean()))
    for k in ("benign_mixed", "benign_refused"):
        if b(k).any(): r["fpr_" + k] = float((pred[b(k)] != "NORMAL").mean())
    rows.append(r)
    s = test[test.kind == "scan"].copy(); s["ok"] = (pred[test.kind.values == "scan"] == s.label.values)
    for (t, n), g in s.groupby(["timing", "ports"]):
        cells.append(dict(method=method, features=feats, train=regime, seed=seed, timing=t, ports=int(n), windows=len(g),
                          packets_median=float(g.n_pkts.median()), recall=float(g.ok.mean()),
                          recall_timed_only=float(g.ok[g.label.isin(TIMED)].mean()) if g.label.isin(TIMED).any() else np.nan))


score("rules", "-", "none", 0, rules(test))
timed_tr = train.label.isin(TIMED)
REGIMES = {"T3+T4": (~timed_tr) | train.timing.isin(["T3", "T4"]), "all_earlier": np.ones(len(train), bool)}
for fname, fn in FEATS.items():
    Xa = np.log1p(fn(train).clip(lower=0).values.astype("float32")); Xb = np.log1p(fn(test).clip(lower=0).values.astype("float32"))
    for regime, mask in REGIMES.items():
        mask = np.asarray(mask); sc = StandardScaler().fit(Xa[mask]); Xtr, Xte = sc.transform(Xa[mask]), sc.transform(Xb)
        ytr = train.label.values.astype(str)[mask]
        for name in ("DT", "RF", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"):
            for seed in SEEDS:
                score(name, fname, regime, seed, fit_predict(name, Xtr, ytr, Xte, seed))
            print(f"done {fname} {regime} {name}", flush=True)
            pd.DataFrame(rows).to_csv(OUT + "_summary.csv", index=False); pd.DataFrame(cells).to_csv(OUT + "_cells.csv", index=False)

R = pd.DataFrame(rows); C = pd.DataFrame(cells)
pd.set_option("display.width", 220)
print("\n=== test data: windows by timing and total ports; median packets per window (non-benign, non-decoy) ===")
s = test[test.label.isin(["SYN", "FIN", "NULL", "XMAS"])]
print(s.pivot_table(index="timing", columns="ports", values="n_pkts", aggfunc="median").to_string())
print("\n=== summary (mean over seeds) ===")
print(R.groupby(["train", "features", "method"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
print("\n=== H1: trained on T3+T4, count features: scan recall by timing x ports (all five models averaged) ===")
h = C[(C.train == "T3+T4") & (C.features == "count19")]
print(h.pivot_table(index="timing", columns="ports", values="recall").round(2).to_string())
for lab, sel in (("scale-free, T3+T4 (five models averaged)", (C.train == "T3+T4") & (C.features == "scalefree14")), ("rules", C.method == "rules")):
    print(f"\n=== scan recall by timing x ports: {lab} ===")
    print(C[sel].pivot_table(index="timing", columns="ports", values="recall").round(2).to_string())
print("DONE")
