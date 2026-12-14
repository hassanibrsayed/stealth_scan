#!/usr/bin/env python3
"""Experiments on the earlier collections (A+B) at window length W, with XGBoost added (post hoc).
Split logic, models and defaults are those of train.py; tuning logic is that of tune.py.
usage: python3 ab_experiments.py DATA_DIR SUFFIX OUTPREFIX PART[,PART...]   PART in indist,cross,tune_xgb"""
import sys, os, itertools, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings("ignore")
DATA, W, OUT, PARTS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")

# reuse the model code of eval_batchC.py (same architectures as train.py)
src = open("scripts/eval_batchC.py").read()
a, b = src.index("def keras_fit_predict"), src.index("rows, cells = [], []")
ns = {"np": np, "EPOCHS": 30}
exec("from sklearn.tree import DecisionTreeClassifier\nfrom sklearn.ensemble import RandomForestClassifier\n"
     "from sklearn.neural_network import MLPClassifier\nfrom sklearn.utils.class_weight import compute_sample_weight\n" + src[a:b], ns)
base_fp = ns["fit_predict"]
head = src[src.index("SCANS = ["):src.index("def read(f)")] + src[src.index("RAT = ["):src.index("def rules(d)")]

df = pd.concat([pd.read_csv(f"{DATA}/{n}_W{W}.csv", keep_default_na=False, na_values=[""]) for n in ("main", "extra", "hard", "hard_b")], ignore_index=True)
df["label"] = df.label.replace({"BUSY": "NORMAL"})
BASE = [c for c in df.columns if c not in ("label", "timing", "group", "src", "w") and not c.startswith("rep_")]
ns2 = {"BASE": BASE}; exec(head, ns2); FEATS = ns2["FEATS"]
y = df.label.values.astype(str); groups = df.group.values; timing = df.timing.astype(str).values
TIMED = {"SYN", "FIN", "NULL", "XMAS", "DECOY"}; is_timed = np.isin(y, list(TIMED))
rules_src = src[src.index("def rules(d)"):a]; ns3 = {"np": np}; exec(rules_src, ns3); rules = ns3["rules"]


from xgb_cpu import xgb_fit_predict as xgb


def fp(name, Xtr, ytr, Xte, seed):
    return xgb(Xtr, ytr, Xte, seed) if name == "XGBoost" else base_fp(name, Xtr, ytr, Xte, seed)


MODELS = ["DT", "RF", "XGBoost", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]
mf1 = lambda yt, p: f1_score(yt, p, labels=np.unique(yt), average="macro", zero_division=0)
X = {k: np.log1p(f(df).clip(lower=0).values.astype("float32")) for k, f in FEATS.items()}


def cross_split(seed):
    rng = np.random.RandomState(seed); ug = np.unique(groups[~is_timed]); rng.shuffle(ug); gtr = set(ug[: len(ug) // 2])
    in_tr = np.where(is_timed, np.isin(timing, ["T3", "T4"]), np.isin(groups, list(gtr)))
    return np.where(in_tr)[0], np.where(~in_tr)[0]


if "indist" in PARTS:
    models = MODELS if "xgbonly" not in PARTS else ["XGBoost"]
    rows = []
    sets = dict(X)
    sets["count18_no_nsrc"] = np.log1p(df[[c for c in BASE if c != "n_src_concurrent"]].clip(lower=0).values.astype("float32"))
    for fname, Xf in sets.items():
        for seed in (0, 1, 2):
            for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Xf, y, groups)):
                sc = StandardScaler().fit(Xf[tr]); A, Bm = sc.transform(Xf[tr]), sc.transform(Xf[te])
                for name in models:
                    p = fp(name, A, y[tr], Bm, seed)
                    rows.append(dict(features=fname, model=name, seed=seed, fold=fold, macro_f1=mf1(y[te], p), acc=float((p == y[te]).mean())))
                print("indist", fname, seed, fold, flush=True)
            pd.DataFrame(rows).to_csv(OUT + "_indist.csv", index=False)
    fr = [dict(seed=s, fold=f, macro_f1=mf1(y[te], rules(df.iloc[te]))) for s in (0, 1, 2)
          for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X["count19"], y, groups))]
    print(pd.DataFrame(rows).groupby(["features", "model"])[["macro_f1", "acc"]].agg(["mean", "std"]).round(4).to_string())
    print("rules, all windows:", round(mf1(y, rules(df)), 4), "| mean over test folds:", round(pd.DataFrame(fr).macro_f1.mean(), 4))

if "cross" in PARTS:
    models = MODELS if "xgbonly" not in PARTS else ["XGBoost"]
    rows = []
    for seed in (0, 1, 2):
        tr, te = cross_split(seed)
        r = dict(features="-", model="rules", seed=seed, macro_f1=mf1(y[te], rules(df.iloc[te])))
        rows.append(r)
        for fname, Xf in X.items():
            sc = StandardScaler().fit(Xf[tr]); A, Bm = sc.transform(Xf[tr]), sc.transform(Xf[te])
            for name in models:
                p = np.asarray(fp(name, A, y[tr], Bm, seed))
                r = dict(features=fname, model=name, seed=seed, macro_f1=mf1(y[te], p))
                for T in ("T1", "T2", "T5", "T6", "T7", "T8", "T9"):
                    m = (timing[te] == T) & np.isin(y[te], list(TIMED | {"CONNECT"}))
                    if m.any(): r["recall_" + T] = float((p[m] == y[te][m]).mean())
                rows.append(r)
                print("cross", fname, name, seed, flush=True)
            pd.DataFrame(rows).to_csv(OUT + "_cross.csv", index=False)
    print(pd.DataFrame(rows).groupby(["features", "model"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())

if "tune_xgb" in PARTS:
    GRID = [dict(n_estimators=n, max_depth=d, learning_rate=l) for n in (100, 300) for d in (3, 6) for l in (0.05, 0.3)]

    def select(Xtr, ytr, gtr, seed):
        best, bs = None, -1
        for cfg in GRID:
            sc_ = []
            for a_, b_ in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr, gtr):
                s = StandardScaler().fit(Xtr[a_])
                sc_.append(mf1(ytr[b_], xgb(s.transform(Xtr[a_]), ytr[a_], s.transform(Xtr[b_]), seed, **cfg)))
            if np.mean(sc_) > bs: best, bs = cfg, float(np.mean(sc_))
        return best, bs

    Xf = X["count19"]; rows = []
    jobs = [("cross", s, *cross_split(s)) for s in (0, 1, 2)]
    jobs += [("nested", f, tr, te) for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xf, y, groups))]
    for part, i, tr, te in jobs:
        seed = i if part == "cross" else 0
        cfg, inner = select(Xf[tr], y[tr], groups[tr], seed)
        sc = StandardScaler().fit(Xf[tr]); p = xgb(sc.transform(Xf[tr]), y[tr], sc.transform(Xf[te]), seed, **cfg)
        r = dict(part=part, i=i, cfg=str(cfg), inner_cv=inner, macro_f1=mf1(y[te], p))
        if part == "cross":
            for T in ("T1", "T2", "T5", "T6", "T7", "T8", "T9"):
                m = (timing[te] == T) & np.isin(y[te], list(TIMED | {"CONNECT"}))
                if m.any(): r["recall_" + T] = float((p[m] == y[te][m]).mean())
        rows.append(r); print(r, flush=True)
        pd.DataFrame(rows).to_csv(OUT + "_tune_xgb.csv", index=False)
print("DONE", flush=True)
