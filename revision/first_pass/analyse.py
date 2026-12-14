#!/usr/bin/env python3
"""Capture-level measures, window-level measures and cluster bootstrap (definitions: ANALYSIS_posthoc_review.md).
usage: python3 scripts/posthoc/analyse.py W PRED.csv OUTPREFIX"""
import sys
import numpy as np, pandas as pd
from scipy.stats import beta

W, PRED, OUT = float(sys.argv[1]), sys.argv[2], sys.argv[3]
B = 10000
P = pd.read_csv(PRED, keep_default_na=False, na_values=[""])
KEY = ["train", "features", "method"]
R = P[(P.method == "rules")]
caps = R.drop_duplicates("group")[["group", "label", "timing", "kind"]].copy()
# every capture that was run: batch C has 276; captures without a window at this length count as not detected
allc = pd.read_csv("data/batch_c_W30.csv", keep_default_na=False, na_values=[""]).drop_duplicates("group")[["group", "label", "timing"]]
allc["label"] = allc.label.replace({"BUSY": "NORMAL"})
allc["kind"] = np.where(allc.label != "NORMAL", "scan", np.where(allc.timing.astype(str).str.startswith("CR"), "benign_refused", "benign_mixed"))
allc = allc.sort_values("group").reset_index(drop=True)
assert len(allc) == 276
G = {g: i for i, g in enumerate(allc.group)}
nC = len(allc)
labels = sorted(R.label.unique()); L = {c: i for i, c in enumerate(labels)}; K = len(labels)
strata = np.where(allc.kind == "scan", allc.label + "_" + allc.timing.astype(str), allc.kind)

# bootstrap multiplicities, the same for all methods
rng = np.random.default_rng(20261130)
M = np.zeros((B, nC), dtype=np.float64)
for s in np.unique(strata):
    idx = np.where(strata == s)[0]
    M[:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=B)

is_scan = (allc.kind == "scan").values
benign = {k: (allc.kind == k).values for k in ("benign_mixed", "benign_refused")}


def f1_from(cm):            # cm [..., K, K] true x pred
    tp = np.diagonal(cm, axis1=-2, axis2=-1); fp = cm.sum(-2) - tp; fn = cm.sum(-1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


per_seed, boot = [], {}
for key, d in P.groupby(KEY, sort=False):
    acc = {}
    for seed, s in d.groupby("seed"):
        ci = s.group.map(G).values; y = s.label.map(L).values
        yp = s.pred.map(L).values.astype(int)
        cm_c = np.zeros((nC, K, K)); np.add.at(cm_c, (ci, y, yp), 1)
        nw = cm_c.sum((1, 2))
        N = L["NORMAL"]
        flagged = np.bincount(ci, weights=(yp != N), minlength=nC)
        correct = np.bincount(ci, weights=(yp == y), minlength=nC)
        det = (flagged > 0).astype(float); iden = ((correct > 0) & is_scan).astype(float)
        maj = ((correct > nw / 2) & is_scan).astype(float)
        s2 = s.assign(f=(s.pred != "NORMAL"))
        first = s2[s2.f].groupby("group").w.min()
        lat = (first[[g for g in first.index if is_scan[G[g]]]] + 1) * W
        cm = cm_c.sum(0); f1 = f1_from(cm)
        tp = cm[np.arange(K) != N][:, np.arange(K) != N].sum(); fn = cm[np.arange(K) != N, N].sum()
        fp = cm[N, np.arange(K) != N].sum(); tn = cm[N, N]
        r = dict(zip(KEY, key)); r["seed"] = seed
        r.update(macro_f1=f1.mean(), bin_precision=tp / (tp + fp) if tp + fp else np.nan, bin_recall=tp / (tp + fn),
                 bin_specificity=tn / (tn + fp), bin_fpr=fp / (tn + fp), bin_fnr=fn / (tp + fn))
        for c, i in L.items():
            r["P_" + c] = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0
            r["R_" + c] = cm[i, i] / cm[i].sum(); r["F1_" + c] = f1[i]
        r.update(cap_detect=det[is_scan].mean(), cap_identify=iden[is_scan].mean(), cap_majority=maj[is_scan].mean(),
                 lat_median=lat.median() if len(lat) else np.nan, lat_max=lat.max() if len(lat) else np.nan)
        for k, m in benign.items():
            r["cap_fa_" + k] = det[m].mean()
            rows_k = (s.kind == k).values
            r["win_fpr_" + k] = float((s.pred.values[rows_k] != "NORMAL").mean()) if rows_k.any() else np.nan
        for t in sorted(allc.timing[is_scan].astype(str).unique()):
            m = is_scan & (allc.timing.astype(str) == t).values
            r["capdet_" + t] = det[m].mean(); r["capid_" + t] = iden[m].mean()
        per_seed.append(r)
        acc[seed] = (cm_c.reshape(nC, -1), det, iden)
    # bootstrap, metric per seed then averaged
    mf, cd, ci_, fa = 0, 0, 0, {k: 0 for k in benign}
    for cmf, det, iden in acc.values():
        mf = mf + f1_from((M @ cmf).reshape(B, K, K)).mean(-1)
        cd = cd + (M @ (det * is_scan)) / (M @ is_scan.astype(float))
        ci_ = ci_ + (M @ iden) / (M @ is_scan.astype(float))
        for k, m in benign.items(): fa[k] = fa[k] + (M @ (det * m)) / (M @ m.astype(float))
    n = len(acc)
    boot[key] = dict(macro_f1=mf / n, cap_detect=cd / n, cap_identify=ci_ / n, **{"cap_fa_" + k: v / n for k, v in fa.items()})
    print("done", key, flush=True)

S = pd.DataFrame(per_seed); S.to_csv(OUT + "_per_seed.csv", index=False)
g = S.groupby(KEY, sort=False)
mean = g.mean(numeric_only=True).drop(columns="seed")
mean.to_csv(OUT + "_mean.csv")
g.agg({"macro_f1": ["min", "max"], "cap_detect": ["min", "max"], "cap_identify": ["min", "max"]}).to_csv(OUT + "_seedrange.csv")

rows = []
q = lambda v: np.percentile(v, [2.5, 97.5])
for key, v in boot.items():
    for metric, arr in v.items():
        lo, hi = q(arr)
        r = dict(zip(KEY, key)); r.update(metric=metric, estimate=mean.loc[key, metric], lo=lo, hi=hi)
        if metric.startswith("cap_fa_") and r["estimate"] in (0.0, 1.0):      # degenerate bootstrap: exact interval
            n = int(benign[metric[7:]].sum()); k = int(round(r["estimate"] * n))
            r["lo"] = beta.ppf(.025, k, n - k + 1) if k > 0 else 0.0
            r["hi"] = beta.ppf(.975, k + 1, n - k) if k < n else 1.0
            r["interval"] = "Clopper-Pearson over %d captures" % n
        else:
            r["interval"] = "cluster bootstrap"
        rows.append(r)
pd.DataFrame(rows).to_csv(OUT + "_ci.csv", index=False)

diffs = []


def pdiff(a, b, what):
    for metric in ("macro_f1", "cap_detect", "cap_identify"):
        d = boot[a][metric] - boot[b][metric]; lo, hi = q(d)
        diffs.append(dict(comparison=what, a="|".join(a), b="|".join(b), metric=metric,
                          diff=mean.loc[a, metric] - mean.loc[b, metric], lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))


models = [m for m in ("DT", "RF", "XGBoost", "MLP", "MLP-balanced", "CNN-BiLSTM", "CNN-BiLSTM-Attn")]
for tr in ("T3+T4", "all_earlier"):
    for m in models:
        pdiff((tr, "scalefree14", m), (tr, "count19", m), "H2 scale-free minus count")
        for f in ("count19", "scalefree14"):
            pdiff(("none", "-", "rules"), (tr, f, m), "H3 rules minus model")
    for f in ("count19", "scalefree14"):
        for m in ("RF", "CNN-BiLSTM", "CNN-BiLSTM-Attn", "MLP"):
            pdiff((tr, f, "XGBoost"), (tr, f, m), "XGBoost minus model")
pd.DataFrame(diffs).to_csv(OUT + "_diffs.csv", index=False)
print("DONE")
