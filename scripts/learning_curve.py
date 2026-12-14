#!/usr/bin/env python3
"""How many timing/evasion conditions must be in training to detect an UNSEEN one?
For every target condition c, train on the base (T3,T4) + every subset S (|S|=k, k=0..6) of the other
conditions, plus half of the NORMAL/CONNECT captures; test on all scans of c + the other half.
Test set for a given (c, seed) is the same for every k, so points along the curve are comparable.
usage: python3 learning_curve.py main_W30.csv extra_W30.csv hard_W30.csv hard_b_W30.csv
"""
import sys, itertools, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in sys.argv[1:]], ignore_index=True)
df["label"] = df["label"].replace({"BUSY": "NORMAL"})
feats = [c for c in df.columns if c not in ("label", "timing", "group") and not c.startswith("rep_")]
X = np.log1p(df[feats].clip(lower=0).values.astype("float32"))
y = df["label"].values.astype(str); timing = df["timing"].astype(str).values; groups = df["group"].values
timed = np.isin(y, ["SYN", "FIN", "NULL", "XMAS", "DECOY"])
BASE = ["T3", "T4"]
POOL = ["T1", "T2", "T5", "T6", "T7", "T8", "T9"]
SEEDS = [0, 1, 2]
MODELS = ["DT", "RF", "MLP"]


def one(model, seed, target, S):
    warnings.filterwarnings("ignore")
    rng = np.random.RandomState(seed)
    ug = np.unique(groups[~timed]); rng.shuffle(ug); neg_tr = np.isin(groups, ug[: len(ug) // 2])
    tr = np.where(np.where(timed, np.isin(timing, BASE + list(S)), neg_tr))[0]
    te_s = np.where(timed & (timing == target))[0]
    te_n = np.where(~timed & ~neg_tr & (y == "NORMAL"))[0]
    sc = StandardScaler().fit(X[tr]); Xtr = sc.transform(X[tr])
    sw = compute_sample_weight("balanced", y[tr])
    if model == "DT":
        m = DecisionTreeClassifier(random_state=seed).fit(Xtr, y[tr], sample_weight=sw)
    elif model == "RF":
        m = RandomForestClassifier(300, random_state=seed, n_jobs=1).fit(Xtr, y[tr], sample_weight=sw)
    else:
        m = MLPClassifier((128, 64), max_iter=300, random_state=seed).fit(Xtr, y[tr])
    ps = m.predict(sc.transform(X[te_s])); pn = m.predict(sc.transform(X[te_n]))
    return dict(model=model, seed=seed, target=target, k=len(S), train_extra="+".join(S) or "-",
                n_test_scan=len(te_s), recall=float((ps == y[te_s]).mean()),
                detected=float((ps != "NORMAL").mean()), fpr_normal=float((pn != "NORMAL").mean()))


jobs = [(m, s, c, S) for m in MODELS for s in SEEDS for c in POOL
        for k in range(len(POOL)) for S in itertools.combinations([p for p in POOL if p != c], k)]
print("fits:", len(jobs), flush=True)
res = pd.DataFrame(Parallel(n_jobs=16)(delayed(one)(*j) for j in jobs))
res.to_csv("learning_curve.csv", index=False)
pd.set_option("display.width", 200)
# average over subsets and seeds inside each target first, so every target weighs the same
t = res.groupby(["model", "k", "target"])[["recall", "detected", "fpr_normal"]].mean().reset_index()
print("\n=== mean over the 7 unseen targets ===")
print(t.groupby(["model", "k"])[["recall", "detected", "fpr_normal"]].mean().round(3).to_string())
for met in ("recall",):
    print(f"\n=== RF {met} per unseen target by k ===")
    print(t[t.model == "RF"].pivot(index="target", columns="k", values=met).round(3).to_string())
r1 = res[(res.model == "RF") & (res.k <= 1)].groupby(["target", "train_extra"])["recall"].mean().reset_index()
print("\n=== RF: recall on unseen target (rows) when ONE extra condition (cols) is added to T3+T4 ('-' = none) ===")
print(r1.pivot(index="target", columns="train_extra", values="recall").round(2).to_string())
# which fixed set of k extra conditions is best? score = mean recall over the targets NOT in the set
rows = []
for (m, S), g in res.groupby(["model", "train_extra"]):
    rows.append((m, S, g.k.iloc[0], g.target.nunique(), g.groupby("target").recall.mean().mean()))
b = pd.DataFrame(rows, columns=["model", "set", "k", "n_unseen", "mean_recall"])
b.to_csv("learning_curve_sets.csv", index=False)
print("\n=== RF: best and worst extra set for each k (mean recall over remaining unseen targets) ===")
for k, g in b[(b.model == "RF") & (b.k > 0)].groupby("k"):
    g = g.sort_values("mean_recall"); print(k, "best:", g.iloc[-1]["set"], round(g.iloc[-1].mean_recall, 3), "| worst:", g.iloc[0]["set"], round(g.iloc[0].mean_recall, 3))
print("DONE")
