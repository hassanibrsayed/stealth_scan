#!/usr/bin/env python3
"""Tasks 1 and 2 (post hoc). Reads the saved predictions only; trains nothing.
usage (from stealth_scan_testbed_work): python3 scripts/revision/analyse.py"""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import beta, t as tdist, wilcoxon
from sklearn.metrics import f1_score

B = 2000
O = "results/revision/"
CL = ["CONNECT", "DECOY", "FIN", "NORMAL", "NULL", "SYN", "XMAS"]; L = {c: i for i, c in enumerate(CL)}; K = 7; N = L["NORMAL"]
rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[""], low_memory=False)
files = [f for f in sorted(glob.glob(O + "parts/*.csv.gz")) if os.path.exists(f.replace(".csv.gz", ".done"))]
P = pd.concat([rd(f) for f in files if not f.endswith(("lc.csv.gz", "external.csv.gz"))], ignore_index=True)
P["timing"] = P.timing.fillna("NA").astype(str)
P["benign_type"] = P.benign_type.fillna("")


def captures(names):
    """every capture that was run (taken from the 30 s files, where each saved capture has at least one window)"""
    d = pd.concat([rd(f"data/{n}_W30.csv")[["group", "label", "timing"]] for n in names]).drop_duplicates("group")
    d["label"] = d.label.replace({"BUSY": "NORMAL"}); d["timing"] = d.timing.fillna("NA").astype(str)
    refused = d.timing.str.startswith("CR"); g = d.group
    d["benign_type"] = np.where(d.label != "NORMAL", "", np.where(refused, "refused",
                       np.where(g.str.startswith("BUSY_H"), "busy_h", np.where(g.str.startswith("BUSY"), "busy", "normal"))))
    if names == ["batch_c"]: d.loc[(d.label == "NORMAL") & ~refused, "benign_type"] = "busy_h"
    return d.reset_index(drop=True)


AB = captures(["main", "extra", "hard", "hard_b"]); BC = captures(["batch_c"])


def f1_from(cm, present):
    tp = np.diagonal(cm, axis1=-2, axis2=-1); fp = cm.sum(-2) - tp; fn = cm.sum(-1) - tp; den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)[..., present].mean(-1)


ci_rows, cap_rows, cond_rows, store = [], [], [], {}
rng = np.random.default_rng(20261130)
GRID = {}


def universe(exp, d_exp):
    """capture list, strata and one shared set of bootstrap multiplicities per experiment"""
    if exp not in GRID:
        U = BC if "batchC" in exp else AB
        if exp in ("cross", "cross_tuned", "w120_cross"):
            scan = U.label.isin(["SYN", "FIN", "NULL", "XMAS", "DECOY"]) & ~U.timing.isin(["T3", "T4"])
            neg = U.group.isin(set(d_exp[~d_exp.label.isin(["SYN", "FIN", "NULL", "XMAS", "DECOY"])].group))
            U = U[scan | neg]
        U = U.reset_index(drop=True)
        by_cond = ("batchC" in exp) or ("cross" in exp)
        strata = np.where(U.label == "NORMAL", "benign_" + U.benign_type, U.label + (("_" + U.timing) if by_cond else ""))
        M = np.zeros((B, len(U)))
        for s in np.unique(strata):
            i = np.where(strata == s)[0]
            M[:, i] = rng.multinomial(len(i), np.ones(len(i)) / len(i), size=B)
        GRID[exp] = (U, M)
    return GRID[exp]


def boot_ratio(M, num, den):
    n, d = M @ num, M @ den
    return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)


for exp, de in P.groupby("experiment", sort=False):
    if exp == "in_dist_nested": continue
    U, M = universe(exp, de)
    G = {g: i for i, g in enumerate(U.group)}; nU = len(U)
    W = 120 if exp.startswith("w120") else 30
    conds = sorted(set(U[U.label != "NORMAL"].timing))
    btypes = sorted(set(U[U.label == "NORMAL"].benign_type))
    for key, d in de.groupby(["regime", "features", "model"], sort=False):
        acc, boots, lat = [], [], []
        for seed, s in d.groupby("seed"):
            if exp in ("cross", "cross_tuned", "w120_cross"):
                held = set(de[(de.seed == seed) & ~de.label.isin(["SYN", "FIN", "NULL", "XMAS", "DECOY"])].group)
                intest = ((U.label.isin(["SYN", "FIN", "NULL", "XMAS", "DECOY"])) | U.group.isin(held)).values
            else:
                intest = np.ones(nU, bool)
            ci = s.group.map(G).values.astype(int); y = s.label.map(L).values.astype(int); yp = s.pred.map(L).values.astype(int)
            cm_c = np.zeros((nU, K, K)); np.add.at(cm_c, (ci, y, yp), 1)
            cnt = lambda mask: np.bincount(ci, weights=mask.astype(float), minlength=nU)
            nw = cnt(np.ones(len(s), bool)); flagged = cnt(yp != N); correct = cnt(yp == y)
            scan = (U.label != "NORMAL").values & intest; ben = (U.label == "NORMAL").values & intest
            det = (flagged > 0).astype(float); typed = (correct > nw / 2).astype(float)
            first = s[s.pred != "NORMAL"].groupby("group").w.min()
            first = first[[g for g in first.index if scan[G[g]]]]
            cm = cm_c.sum(0); present = np.where(cm.sum(1) > 0)[0]
            r = {"macro_f1": f1_from(cm, present)}
            bt = {"macro_f1": f1_from((M @ cm_c.reshape(nU, -1)).reshape(B, K, K), present)}

            def ratio(name, num, den):
                if den.sum() == 0: return
                r[name] = (num * den).sum() / den.sum(); bt[name] = boot_ratio(M, num * den, den.astype(float))

            ratio("cap_detection", det, scan); ratio("cap_correct_type", typed, scan); ratio("cap_false_alarm", det, ben)
            tp = cm[np.arange(K) != N][:, np.arange(K) != N].sum()
            r["win_scan_flag_recall"] = tp / cm[np.arange(K) != N].sum() if cm[np.arange(K) != N].sum() else np.nan
            wscan_all = cnt(y != N); wcorr_scan = cnt((y != N) & (yp == y))
            r["win_scan_recall"] = wcorr_scan[intest].sum() / wscan_all[intest].sum()
            bt["win_scan_recall"] = boot_ratio(M, wcorr_scan * intest, wscan_all * intest)
            for c in conds:
                m = scan & (U.timing == c).values
                ratio(f"cap_detection[{c}]", det, m); ratio(f"cap_correct_type[{c}]", typed, m)
                mw = m.astype(float)
                if (wscan_all * mw).sum():
                    r[f"win_recall[{c}]"] = (wcorr_scan * mw).sum() / (wscan_all * mw).sum()
                    bt[f"win_recall[{c}]"] = boot_ratio(M, wcorr_scan * mw, wscan_all * mw)
            wben = cnt(y == N); wfp = cnt((y == N) & (yp != N))
            if (wben * intest).sum():
                r["win_fpr"] = (wfp * intest).sum() / (wben * intest).sum(); bt["win_fpr"] = boot_ratio(M, wfp * intest, wben * intest)
            for b in btypes:
                m = ben & (U.benign_type == b).values
                ratio(f"cap_false_alarm[{b}]", det, m)
                mw = m.astype(float)
                if (wben * mw).sum():
                    r[f"win_fpr[{b}]"] = (wfp * mw).sum() / (wben * mw).sum(); bt[f"win_fpr[{b}]"] = boot_ratio(M, wfp * mw, wben * mw)
                    r[f"_n[{b}]"] = m.sum()
            r["_n_scan_caps"] = scan.sum(); r["_n_benign_caps"] = ben.sum()
            r["_scan_caps_without_window"] = (scan & (nw == 0)).sum()
            r["latency_start_median_s"] = float((first * W).median()) if len(first) else np.nan
            r["latency_end_median_s"] = float(((first + 1) * W).median()) if len(first) else np.nan
            r["latency_end_max_s"] = float(((first + 1) * W).max()) if len(first) else np.nan
            r["seed"] = seed
            acc.append(r); boots.append(bt)
        S = pd.DataFrame(acc)
        base = dict(experiment=exp, regime=key[0], features=key[1], model=key[2])
        cap_rows.extend([{**base, **r} for r in acc])
        merged = {m: np.nanmean(np.vstack([b[m] for b in boots if m in b]), axis=0) for m in boots[0]}
        store[(exp,) + key] = (merged, S.mean(numeric_only=True))
        for metric, arr in merged.items():
            est = S[metric].mean(); lo, hi = np.nanpercentile(arr, [2.5, 97.5]); how = "cluster bootstrap"
            is_prop = metric.startswith(("cap_", "win_fpr"))
            # 0 or 1, or no variation at all inside the resampling strata: the bootstrap interval is degenerate
            if is_prop and (abs(est) < 1e-12 or abs(est - 1) < 1e-12 or hi - lo < 1e-9):
                tag = metric[metric.find("[") + 1:-1] if "[" in metric else None
                if metric.startswith("cap_false_alarm"):
                    n = int(S[f"_n[{tag}]"].min() if tag else S["_n_benign_caps"].min())
                elif metric.startswith("win_fpr"):
                    n = int(S[f"_n[{tag}]"].min() if tag else S["_n_benign_caps"].min())
                else:
                    Uc = U[(U.label != "NORMAL") & ((U.timing == tag) if tag else True)]; n = len(Uc)
                k = int(round(est * n))
                lo = beta.ppf(.025, k, n - k + 1) if k > 0 else 0.0
                hi = beta.ppf(.975, k + 1, n - k) if k < n else 1.0
                how = f"Clopper-Pearson over {n} captures"
            ci_rows.append({**base, "metric": metric, "estimate": est, "ci_low": lo, "ci_high": hi,
                            "seed_min": S[metric].min(), "seed_max": S[metric].max(), "interval": how})
        print("done", exp, key, flush=True)

CI = pd.DataFrame(ci_rows); CI.to_csv(O + "ci_tables.csv", index=False)
CAP = pd.DataFrame(cap_rows); CAP.to_csv(O + "capture_level_per_seed.csv", index=False)
CAP.groupby(["experiment", "regime", "features", "model"], sort=False).mean(numeric_only=True).drop(columns="seed").to_csv(O + "capture_level_mean.csv")

# ---- paired differences ----
D = []


def pdiff(a, b, what):
    if a not in store or b not in store: return
    for metric in ("macro_f1", "win_scan_recall", "cap_detection", "cap_correct_type", "cap_false_alarm"):
        if metric not in store[a][0] or metric not in store[b][0]: continue
        x = store[a][0][metric] - store[b][0][metric]; lo, hi = np.nanpercentile(x, [2.5, 97.5])
        D.append(dict(comparison=what, experiment=a[0], a="|".join(a[1:]), b="|".join(b[1:]), metric=metric,
                      diff=store[a][1][metric] - store[b][1][metric], ci_low=lo, ci_high=hi, excludes_zero=bool(lo > 0 or hi < 0)))


for k in list(store):
    exp, reg, feat, model = k
    if model != "RF" and model != "rules": pdiff((exp, reg, feat, "RF"), k, "RF minus model")
    if feat == "norm14": pdiff(k, (exp, reg, "count19", model), "normalised minus count")
    if model not in ("rules",):
        for rk in [r for r in store if r[0] == exp and r[3] == "rules"]:
            pdiff(rk, k, "rules minus model")
pd.DataFrame(D).to_csv(O + "paired_differences.csv", index=False)

# ---- in-distribution: Nadeau-Bengio corrected resampled t-test (Wilcoxon kept for reference) ----
T = []
for exp in ("in_dist", "w120_in_dist"):
    d = P[P.experiment == exp]
    if not len(d): continue
    f = d.groupby(["features", "model", "seed", "fold"]).apply(
        lambda s: f1_score(s.label, s.pred, labels=np.unique(s.label), average="macro", zero_division=0), include_groups=False)
    f.rename("macro_f1").reset_index().assign(experiment=exp).to_csv(O + f"{exp}_per_split.csv", index=False)

    def test(a, b, what):
        try: x = (f.loc[a] - f.loc[b]).dropna().values
        except KeyError: return
        J = len(x)
        if J != 15: return
        v = x.var(ddof=1); se = np.sqrt((1 / J + 0.25) * v); m = x.mean()
        p = 2 * tdist.sf(abs(m / se), J - 1) if se > 0 else 1.0
        half = tdist.ppf(.975, J - 1) * se
        T.append(dict(experiment=exp, comparison=what, a="|".join(a), b="|".join(b), mean_diff=m, ci_low=m - half, ci_high=m + half,
                      sd_of_split_diffs=x.std(ddof=1), p_nadeau_bengio=p, p_wilcoxon=wilcoxon(x).pvalue if np.any(x != 0) else 1.0))

    feats = sorted({i[0] for i in f.index}); models = sorted({i[1] for i in f.index})
    for ft in feats:
        for m in models:
            if m != "RF": test((ft, "RF"), (ft, m), "RF minus model")
    test(("count19", "CNN-BiLSTM-Attn"), ("count19", "CNN-BiLSTM"), "Attn minus CNN-BiLSTM")
    for m in models: test(("norm14", m), ("count19", m), "normalised minus count")
pd.DataFrame(T).to_csv(O + "nadeau_bengio.csv", index=False)

# ---- external: 14 runs (frozen window-level share stays primary; run level is post hoc) ----
if os.path.exists(O + "parts/external.done"):
    e = rd(O + "parts/external.csv.gz")
    e = e[(e.label != "UNLABELLED")]
    e["correct"] = (e.pred == e.label).astype(float); e["flag"] = (e.pred != "NORMAL").astype(float)
    run = e.groupby(["regime", "features", "model", "seed", "src", "label"]).agg(windows=("pred", "size"), share_correct=("correct", "mean"),
                                                                                 detected=("flag", "max")).reset_index()
    run["typed_majority"] = (run.share_correct > 0.5).astype(float)
    run.to_csv(O + "external_per_run.csv", index=False)
    inv = run[~run.label.str.startswith("OOV")]; w = e[~e.label.str.startswith("OOV")]
    k = ["regime", "features", "model"]
    out = pd.DataFrame({"window_share_correct_frozen_primary": w.groupby(k + ["seed"]).correct.mean().groupby(k).mean(),
                        "run_mean_share_correct_posthoc": inv.groupby(k + ["seed"]).share_correct.mean().groupby(k).mean(),
                        "runs_detected_posthoc": inv.groupby(k + ["seed"]).detected.mean().groupby(k).mean(),
                        "runs_majority_correct_posthoc": inv.groupby(k + ["seed"]).typed_majority.mean().groupby(k).mean(),
                        "n_runs": inv.groupby(k).src.nunique()})
    out.to_csv(O + "external_summary.csv")
    print(out.round(3).to_string())
print("DONE")
