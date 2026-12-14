#!/usr/bin/env python3
"""Per-window predictions for batch C (post hoc). Rules and models are imported from the frozen eval_batchC.py.
usage (from stealth_scan_testbed_work): python3 scripts/posthoc/run_preds.py W REEXTRACT_DIR OUT.csv"""
import sys, os, tempfile, shutil
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

W, X, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NAMES = ("main", "extra", "hard", "hard_b", "batch_c")
rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[""])
tdir = tempfile.mkdtemp()
for n in NAMES:      # 30 s: the frozen feature files themselves; other lengths: the re-extracted ones
    src = f"data/{n}_W30.csv" if W == "30" else f"{X}/{n}_W{W}.csv"
    shutil.copy(src, f"{tdir}/{n}_W30.csv" if n != "batch_c" else f"{tdir}/batch_c.csv")

src = open("scripts/eval_batchC.py").read()
head = src[:src.index("rows, cells = [], []")]
ns = {"__name__": "batchc"}; saved = sys.argv
sys.argv = ["eval_batchC.py", f"{tdir}/batch_c.csv", "--train-dir", tdir]
exec(compile(head, "eval_batchC.py", "exec"), ns); sys.argv = saved
train, test, FEATS, rules, fit_predict = (ns[k] for k in ("train", "test", "FEATS", "rules", "fit_predict"))

# window index and source address come from the re-extraction; rows must line up one to one
extra = rd(f"{X}/batch_c_W{W}.csv")
assert len(extra) == len(test) and (extra.group.values == test.group.values).all() and (extra.n_pkts.values == test.n_pkts.values).all()
test = test.assign(src=extra.src.values, w=extra.w.values)


from xgb_cpu import xgb_fit_predict as xgb


def mlp_bal(Xtr, ytr, Xte, seed):
    return MLPClassifier((128, 64), max_iter=300, random_state=seed).fit(
        Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr)).predict(Xte)


preds = []


def keep(method, feats, regime, seed, p):
    d = test[["group", "src", "w", "label", "timing", "kind", "ports", "n_pkts"]].copy()
    d["method"], d["features"], d["train"], d["seed"], d["pred"] = method, feats, regime, seed, np.asarray(p).astype(str)
    preds.append(d)


keep("rules", "-", "none", 0, rules(test))
timed = train.label.isin(ns["TIMED"])
REG = {"T3+T4": (~timed) | train.timing.isin(["T3", "T4"]), "all_earlier": np.ones(len(train), bool)}
for fname, fn in FEATS.items():
    Xa = np.log1p(fn(train).clip(lower=0).values.astype("float32")); Xb = np.log1p(fn(test).clip(lower=0).values.astype("float32"))
    for regime, mask in REG.items():
        mask = np.asarray(mask); sc = ns["StandardScaler"]().fit(Xa[mask]); Xtr, Xte = sc.transform(Xa[mask]), sc.transform(Xb)
        ytr = train.label.values.astype(str)[mask]
        for name in ("DT", "RF", "XGBoost", "MLP", "MLP-balanced", "CNN-BiLSTM", "CNN-BiLSTM-Attn"):
            for seed in (0, 1, 2):
                if name == "XGBoost": p = xgb(Xtr, ytr, Xte, seed)
                elif name == "MLP-balanced": p = mlp_bal(Xtr, ytr, Xte, seed)
                else: p = fit_predict(name, Xtr, ytr, Xte, seed)
                keep(name, fname, regime, seed, p)
            print(f"done W={W} {fname} {regime} {name}", flush=True)
            pd.concat(preds).to_csv(OUT, index=False)
print("DONE", flush=True)
