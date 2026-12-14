#!/usr/bin/env python3
"""Revision round 2, task 1 (post hoc): check the XGBoost results of V4 with the standard XGBClassifier API (CPU build in
a separate virtual environment) and with sklearn's HistGradientBoostingClassifier.
usage (from stealth_scan_testbed_work): ~/xgbcpu/bin/python scripts/revision2/xgb_check.py REEXTRACT_DIR"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, sklearn, xgboost
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

XDIR = sys.argv[1]
O = "results/revision2/"
# same loading, feature and split code as the V4 run
src = open("scripts/revision/run_all.py").read()
sys.path.insert(0, os.path.abspath("scripts/revision"))
ns = {"__file__": os.path.abspath("scripts/revision/run_all.py"), "__name__": "ra"}
saved = sys.argv; sys.argv = ["run_all.py", XDIR, "none"]
exec(compile(src[:src.index("ALL6 = [")], "run_all.py", "exec"), ns); sys.argv = saved
load, features, cross_split, COLL, SCANS = (ns[k] for k in ("load", "features", "cross_split", "COLL", "SCANS_TIMED"))
rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[""], low_memory=False)


def standard(Xtr, ytr, Xte, seed):
    classes, idx = np.unique(ytr, return_inverse=True)
    m = xgboost.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, device="cpu", tree_method="hist", random_state=seed)
    m.fit(Xtr, idx, sample_weight=compute_sample_weight("balanced", ytr))
    return classes[m.predict(Xte)]


def histgb(Xtr, ytr, Xte, seed):
    m = HistGradientBoostingClassifier(class_weight="balanced", max_iter=100, learning_rate=0.3, max_depth=6,
                                       early_stopping=False, random_state=seed)
    return m.fit(Xtr, ytr).predict(Xte)


rows = []


def run(exp, regime, kind, seed, Xtr_raw, ytr, Xte_raw, test):
    sc = StandardScaler().fit(Xtr_raw); A, B = sc.transform(Xtr_raw), sc.transform(Xte_raw)
    for name, f in (("standard", standard), ("histgb", histgb)):
        d = test[["window_id", "group", "label"]].copy()
        d["experiment"], d["regime"], d["features"], d["seed"], d["impl"], d["pred"] = exp, regime, kind, seed, name, np.asarray(f(A, ytr, B, seed)).astype(str)
        rows.append(d)


d = load(COLL, 30); bc = load(("batch_c",), 30); y = d.label.values.astype(str)
for seed in (0, 1, 2):
    tr, te = cross_split(d, seed)
    for kind in ("count19", "norm14"):
        X = features(d, kind)
        run("cross", "T3+T4", kind, seed, X[tr], y[tr], X[te], d.iloc[te])
timed = d.label.isin(SCANS)
REG = {"T3+T4": ((~timed) | d.timing.isin(["T3", "T4"])).values, "all_earlier": np.ones(len(d), bool)}
train_sets = {}
for kind in ("count19", "norm14"):
    Xa, Xb = features(d, kind), features(bc, kind)
    for regime, mask in REG.items():
        for seed in (0, 1, 2):
            run("batchC", regime, kind, seed, Xa[mask], y[mask], Xb, bc)
    x = rd("data/ext_W30.csv")
    x["window_id"] = [f"ext_W30:{i}" for i in range(len(x))]
    TAB = {"SYN": (140, 150, 160), "CONNECT": (142, 152), "NULL": (143, 153, 162), "XMAS": (144, 154, 163), "FIN": (145, 156, 164),
           "OOV_ACK": (146, 157, 165), "OOV_WINDOW": (147,), "OOV_MAIMON": (148,), "OOV_FULLXMAS": (155,)}
    by = {f"192.168.181.{n}": c for c, nn in TAB.items() for n in nn}
    x["label"] = [by.get(s, "UNLABELLED") for s in x.src]
    full_tr = d[(~timed) | d.timing.isin(["T3", "T4"])]
    for regime, trn in (("T3+T4", full_tr), ("all_earlier", d), ("all_own", pd.concat([d, bc], ignore_index=True))):
        Xt = features(trn, kind); Xe = features(x.drop(columns=["window_id"]), kind)
        for seed in (0, 1, 2):
            run("external", regime, kind, seed, Xt, trn.label.values.astype(str), Xe, x)
    print("done", kind, flush=True)
P = pd.concat(rows, ignore_index=True)
P.to_csv(O + "xgb_check_predictions.csv.gz", index=False)

# V4 predictions (xgb_cpu.py)
v4 = []
for part in ("cross", "batchC", "external"):
    z = rd(f"results/revision/parts/{part}.csv.gz"); z = z[z.model == "XGBoost"]
    v4.append(z[["experiment", "regime", "features", "seed", "window_id", "group", "label", "pred"]])
v4 = pd.concat(v4, ignore_index=True); v4["impl"] = "xgb_cpu"
A = pd.concat([v4, P], ignore_index=True)


def metric(g):
    if g.experiment.iloc[0] == "external":       # frozen primary measure: share of in-vocabulary windows with the correct class
        h = g[~g.label.str.startswith("OOV") & (g.label != "UNLABELLED")]
        return float((h.pred == h.label).mean())
    return f1_score(g.label, g.pred, labels=np.unique(g.label), average="macro", zero_division=0)


K = ["experiment", "regime", "features"]
m = A.groupby(K + ["impl", "seed"])[["experiment", "label", "pred"]].apply(lambda g: metric(g.assign(experiment=g.experiment))).rename("v").reset_index()
tab = m.groupby(K + ["impl"]).v.mean().unstack("impl")
rng = m.groupby(K + ["impl"]).v.agg(lambda s: s.max() - s.min()).unstack("impl")
key = ["experiment", "regime", "features", "seed", "window_id"]
j = v4.merge(P[P.impl == "standard"], on=key, suffixes=("_v4", "_std"))
assert len(j) == len(v4)
agree = (j.pred_v4 == j.pred_std).groupby([j.experiment, j.regime, j.features]).mean()
tab["diff_standard_vs_v4"] = (tab.standard - tab.xgb_cpu).abs()
tab["diff_histgb_vs_v4"] = (tab.histgb - tab.xgb_cpu).abs()
tab["max_abs_diff"] = tab[["xgb_cpu", "standard", "histgb"]].max(axis=1) - tab[["xgb_cpu", "standard", "histgb"]].min(axis=1)
tab["window_agreement_standard_v4"] = agree
tab["seed_range_standard"] = rng.standard
tab.to_csv(O + "xgb_check.csv")
pd.set_option("display.width", 220)
print(tab.round(4).to_string())
print("max |standard - xgb_cpu|:", tab.diff_standard_vs_v4.max(), "| min window agreement:", agree.min(), "| xgboost", xgboost.__version__, "sklearn", sklearn.__version__)

# batch C, capture detection and refused-only false positives for the standard implementation
b = P[(P.experiment == "batchC") & (P.impl == "standard")].merge(bc[["window_id", "timing", "benign_type"]], on="window_id")
for (reg, ft), g in b.groupby(["regime", "features"]):
    s = g.assign(f=g.pred != "NORMAL").groupby(["seed", "group", "label", "benign_type"], dropna=False).f.max().reset_index()
    print(reg, ft, "capture detection", round(s[s.label != "NORMAL"].groupby("seed").f.mean().mean(), 3),
          "| refused-only window FPR", round(float((g[g.benign_type == "refused"].pred != "NORMAL").mean()), 3))

# task 1 step 5: do RF, MLP and MLP-balanced predict the same labels on batch C (all earlier, norm14)?
z = rd("results/revision/parts/batchC.csv.gz"); z = z[(z.regime == "all_earlier") & (z.features == "norm14")]
w = z.pivot_table(index=["window_id"], columns=["model", "seed"], values="pred", aggfunc="first")
print("\nper-window agreement, batch C all_earlier norm14 (share of windows with the same label)")
base = w[("RF", 0)]
print({f"{mm}/seed{s}": round(float((w[(mm, s)] == base).mean()), 4) for mm in ("RF", "MLP", "MLP-balanced", "CNN-BiLSTM", "DT") for s in (0, 1, 2)})
one = z[(z.model == "RF") & (z.seed == 0)]
print(pd.crosstab(one.label, one.pred).to_string())
print("DONE")
