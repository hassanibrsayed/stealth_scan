#!/usr/bin/env python3
"""Task 5 supplementary tables and the numeric parts of the SUMMARY_taskN.md files (reads saved files only)."""
import os, numpy as np, pandas as pd
O = "results/revision/"
X = os.path.expanduser("~/ph_raw/out")
rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[""], low_memory=False)
CL = ["CONNECT", "DECOY", "FIN", "NORMAL", "NULL", "SYN", "XMAS"]


def md(df):
    df = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    cell = lambda v: "-" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows) + "\n"


# ---- per-class precision / recall / specificity / FPR / FNR, benign split by type (mean over seeds) ----
rows = []
for part in ("indist_count19", "indist_norm14", "cross", "batchC"):
    d = rd(O + f"parts/{part}.csv.gz"); d["benign_type"] = d.benign_type.fillna("")
    for key, g in d.groupby(["experiment", "regime", "features", "model"], sort=False):
        per = []
        for seed, s in g.groupby("seed"):
            for c in CL:
                y = s.label == c; p = s.pred == c
                tp, fp, fn, tn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()
                per.append(dict(seed=seed, cls=c, precision=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan,
                                specificity=tn / (tn + fp), fpr=fp / (tn + fp), fnr=fn / (tp + fn) if tp + fn else np.nan,
                                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, support=tp + fn))
            for b in ("normal", "busy", "busy_h", "refused"):
                m = s.benign_type == b
                if m.any():
                    f = float((s.pred[m] != "NORMAL").mean())
                    per.append(dict(seed=seed, cls="benign:" + b, specificity=1 - f, fpr=f, support=int(m.sum())))
        t = pd.DataFrame(per).groupby("cls", sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
        for r in t.to_dict("records"):
            rows.append(dict(zip(["experiment", "regime", "features", "model"], key), **r))
pd.DataFrame(rows).round(4).to_csv(O + "supp_per_class.csv", index=False)

# ---- batch C composition ----
w = rd("data/batch_c_W30.csv"); w["ports"] = w.group.str.extract(r"_n(\d+)r\d+$")[0]
w["kind"] = np.where(w.group.str.startswith("BUSY"), np.where(w.timing.astype(str).str.startswith("CR"), "benign refused-only", "benign mixed (BUSY_H type)"), w.label)
comp = w.groupby(["kind", w.timing.where(~w.group.str.startswith("BUSY"), "-").rename("timing"), w.ports.fillna("-")]).agg(
    captures=("group", "nunique"), windows=("group", "size"), median_packets=("n_pkts", "median"))
comp.to_csv(O + "supp_batchC_composition.csv")

# ---- dataset table ----
ds = []
for name, n in (("main", "main_W30"), ("extra", "extra_W30"), ("hard", "hard_W30"), ("hard_b", "hard_b_W30"), ("batch C", "batch_c_W30"), ("external", "ext_W30")):
    d = rd(f"data/{n}.csv"); dr = rd(f"{X}/{'batch_c' if name == 'batch C' else name}_W30_dropped.csv") if name != "external" else None
    ds.append({"collection": name, "captures_with_a_window": d.group.nunique(), "windows": len(d),
               "discarded_1_packet_windows": len(dr) if dr is not None else "not computed"})
ds = pd.DataFrame(ds); ds.to_csv(O + "supp_dataset.csv", index=False)
sz = []
for part in ("indist_count19", "cross", "batchC"):
    d = rd(O + f"parts/{part}.csv.gz"); d = d[(d.model == "RF")]
    total = 2080
    for key, g in d.groupby(["experiment", "regime", "features", "seed", "fold"]):
        sz.append(dict(experiment=key[0], regime=key[1], features=key[2], seed=key[3], fold=key[4], test_windows=len(g), test_captures=g.group.nunique()))
sz = pd.DataFrame(sz)
ab = pd.concat([rd(f"data/{n}_W30.csv") for n in ("main", "extra", "hard", "hard_b")])
timed = ab.label.isin(["SYN", "FIN", "NULL", "XMAS", "DECOY"]); t34 = (~timed) | ab.timing.isin(["T3", "T4"])
sz["train_windows"] = np.nan
sz.loc[sz.experiment == "in_dist", "train_windows"] = len(ab) - sz.test_windows
for i in sz.index[sz.experiment == "cross"]:
    sz.loc[i, "train_windows"] = len(ab) - sz.test_windows[i]
sz.loc[(sz.experiment == "batchC") & (sz.regime == "T3+T4"), "train_windows"] = int(t34.sum())
sz.loc[(sz.experiment == "batchC") & (sz.regime == "all_earlier"), "train_windows"] = len(ab)
sz = sz[sz.regime != "none"]
sz.to_csv(O + "supp_train_test_sizes.csv", index=False)

# ---- summaries ----
CI = rd(O + "ci_tables.csv")
CI["v"] = CI.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1)


def ci_table(exp, metrics, **flt):
    d = CI[(CI.experiment == exp) & CI.metric.isin(metrics)]
    for k, v in flt.items(): d = d[d[k] == v]
    t = d.pivot_table(index=["regime", "features", "model"], columns="metric", values="v", aggfunc="first")
    return md(t[[m for m in metrics if m in t]].reset_index())


M = rd(O + "capture_level_mean.csv")
bc = M[M.experiment == "batchC"]
s1 = "# Task 1 - capture-level evaluation (post hoc)\n\nDefinitions as in REVISION_TASKS.md. Mean over seeds; intervals in ci_tables.csv. Full per-condition and per-benign-type detail: capture_level_mean.csv.\n\n"
s1 += "## Batch C\n\n" + ci_table("batchC", ["cap_detection", "cap_correct_type", "cap_false_alarm[refused]", "cap_false_alarm[busy_h]"])
s1 += "\n## Detection latency, batch C (detected scan captures only)\n\n`start` is the start of the first flagged window (definition of the task file); a detector can only act when that window closes, so `end` is the realistic delay. The window grid starts at the first packet of the capture, which favours the detector.\n\n"
s1 += md(bc[["regime", "features", "model", "latency_start_median_s", "latency_end_median_s", "latency_end_max_s"]])
s1 += "\n## Cross-condition\n\n" + ci_table("cross", ["cap_detection", "cap_correct_type", "cap_false_alarm"])
s1 += "\n## External, 14 runs (window share is the frozen primary measure; the other columns are post hoc)\n\n" + md(rd(O + "external_summary.csv"))
s1 += """
## The 19 captures without a window
The task file assumes they are scan captures to be counted as missed. They are not. The 906 saved PCAP files of the first
collections all have at least one window. The gap to 925 is entirely in the BUSY (benign) captures of the extra session:
IDs 13-15, 19-26 and 31-38 are in neither the archive nor the feature file (21 of 40 present). The inspected run.log holds
only Nmap output, so there is no record of whether they were captured. They are therefore NOT counted in any measure,
and the sentence "925 captures (906 with at least one usable window)" is not supported until the author checks
~/pcaps2_extra on the attacker VM.
"""
open(O + "SUMMARY_task1.md", "w").write(s1)

nb = rd(O + "nadeau_bengio.csv"); pdif = rd(O + "paired_differences.csv")
pdif["v"] = pdif.apply(lambda r: f"{r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", axis=1)
s2 = "# Task 2 - statistics (post hoc)\n\nCluster bootstrap over captures, 2,000 replicates, stratified (label x timing for batch C and cross; label in distribution; benign by type). The intervals reflect the sampling of test captures only. For proportions of exactly 0 or 1, or without variation inside the strata, an exact Clopper-Pearson interval over captures is given instead (column `interval`); for seed-averaged proportions it uses the rounded count and is approximate. In-distribution macro-F1 here is pooled over the held-out windows of a seed, so it can differ slightly from the mean over 15 folds.\n"
for comp_name, exp in (("normalised minus count", "batchC"), ("rules minus model", "batchC"), ("normalised minus count", "cross"), ("RF minus model", "cross")):
    d = pdif[(pdif.experiment == exp) & (pdif.comparison == comp_name) & (pdif.metric == "macro_f1")]
    s2 += f"\n## {exp}: {comp_name}, macro-F1\n\n" + md(d[["a", "b", "v"]])
s2 += "\n## Batch C, macro-F1 with seed range\n\n" + md(CI[(CI.experiment == "batchC") & (CI.metric == "macro_f1")][["regime", "features", "model", "v", "seed_min", "seed_max"]])
s2 += "\n## In distribution, corrected resampled t-test (Nadeau-Bengio), W = 30 s\n\nThe Wilcoxon p values are kept for reference; that test treats the 15 overlapping splits as independent.\n\n"
s2 += md(nb[nb.experiment == "in_dist"][["comparison", "a", "b", "mean_diff", "ci_low", "ci_high", "p_nadeau_bengio", "p_wilcoxon"]].round(4))
open(O + "SUMMARY_task2.md", "w").write(s2)

s3 = "# Task 3 - gradient boosting and weighted MLP (post hoc; added after freezing for batch C and external)\n\nXGBoost 3.4.1 on CPU (LightGBM is not installed). Balanced sample weights. Defaults: 100 rounds, depth 6, learning rate 0.3. Tuning grid: max_leaves {15, 31} (leaf-wise growth), rounds {200, 500}, learning rate {0.05, 0.1}, inner grouped 3-fold CV on the training part. The installed XGBoost fails with a CUDA driver error inside train(); the Booster is updated directly (scripts/revision/xgb_cpu.py).\n"
for exp in ("in_dist", "cross", "cross_tuned", "batchC"):
    d = CI[(CI.experiment == exp) & (CI.metric == "macro_f1") & CI.model.isin(["XGBoost", "RF", "DT", "MLP", "MLP-balanced"])]
    s3 += f"\n## {exp}, macro-F1\n\n" + md(d[["regime", "features", "model", "v"]])
lc = pd.concat([rd("results/learning_curve.csv"), rd(O + "lc_xgboost.csv")])
t = lc.groupby(["model", "k", "target"]).recall.mean().groupby(level=[0, 1]).mean().unstack()
t.columns = [f"k={c}" for c in t.columns]
s3 += "\n## Learning curve, recall (correct class) averaged over the 7 unseen targets; DT, RF, MLP as published\n\n" + md(t.reset_index())
s3 += "\n## External\n\nSee external_summary.csv (rows with model XGBoost).\n"
open(O + "SUMMARY_task3.md", "w").write(s3)


def share(part, regime, col):
    d = rd(O + f"parts/{part}.csv.gz"); d = d[(d.label != "NORMAL")].copy()
    if regime: d = d[d.regime.isin([regime, "none"])]
    d["v"] = (d.pred == d.label) if col == "correct" else (d.pred != "NORMAL")
    t = d.groupby(["features", "model", "timing", "seed"]).v.mean().groupby(level=[0, 1, 2]).mean().unstack().round(2)
    return md(t.reset_index())


s4 = "# Task 4 - window length 120 s (post hoc)\n\nRe-extraction at 30 s reproduced main, extra, hard, hard_b and batch C row for row (maximum difference 0), and at 120 s reproduced the existing main_W120.csv.\n\n**Caveat:** a longer window changes more than the packet count of slow scans: pkts_per_s is divided by W, windows of other classes are regrouped, and the set of windows (and for the cross split, the data) differs. It does not isolate volume.\n\n## Packets per window, SYN/FIN/NULL/XMAS (median)\n\n"
pk = []
for src, names in (("first collections", ("main", "extra", "hard", "hard_b")), ("batch C", ("batch_c",))):
    for W in (30, 120):
        d = pd.concat([rd(f"{X}/{n}_W{W}.csv") for n in names]); s = d[d.label.isin(["SYN", "FIN", "NULL", "XMAS"])]
        dr = pd.concat([rd(f"{X}/{n}_W{W}_dropped.csv") for n in names])
        r = {"data": src, "W": W}; r.update(s.groupby("timing").n_pkts.median().to_dict()); r["windows"] = len(d); r["discarded_1pkt_windows"] = len(dr)
        pk.append(r)
pk = pd.DataFrame(pk); pk.to_csv(O + "w120_packets_per_window.csv", index=False)
s4 += md(pk[["data", "W"] + [c for c in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9") if c in pk] + ["windows", "discarded_1pkt_windows"]])
for part30, part120, reg, title in (("cross", "w120_cross", None, "Cross-condition (train T3+T4)"), ("batchC", "w120_batchC", "T3+T4", "Batch C, trained on T3+T4")):
    for col, name in (("correct", "share of scan windows given the correct class"), ("flag", "share flagged as any scan")):
        for p, W in ((part30, 30), (part120, 120)):
            s4 += f"\n## {title}: {name}, W = {W} s\n\n" + share(p, reg, col)
for exp in ("w120_in_dist", "w120_cross", "w120_batchC"):
    s4 += f"\n## {exp}\n\n" + ci_table(exp, ["macro_f1", "cap_detection", "cap_false_alarm"])
# batch C by timing x ports (counterpart of Table L)
for p, W in (("batchC", 30), ("w120_batchC", 120)):
    d = rd(O + f"parts/{p}.csv.gz"); d = d[(d.regime == "T3+T4") & (d.features == "count19") & (d.model != "MLP-balanced") & (d.model != "XGBoost") & (d.label != "NORMAL")].copy()
    d["ok"] = d.pred == d.label
    t = d.groupby(["timing", "ports"]).ok.mean().unstack().round(2)
    s4 += f"\n## Batch C recall (correct class) by timing x ports, count19, T3+T4, mean of the five frozen models, W = {W} s\n\n" + md(t.reset_index())
open(O + "SUMMARY_task4.md", "w").write(s4)

s5 = "# Task 5 - supplementary tables\n\n- supp_per_class.csv: per-class precision, recall, specificity, FPR, FNR, F1, with benign split into normal / busy / busy_h / refused.\n- supp_batchC_composition.csv\n- supp_train_test_sizes.csv\n- software_versions.md\n\n## Dataset (W = 30 s)\n\n" + md(ds)
s5 += "\n## Batch C composition\n\n" + md(comp.reset_index())
open(O + "SUMMARY_task5.md", "w").write(s5)

s0 = "# Task 0 - saved predictions and reproduction check\n\nPredictions: results/revision/parts/*.csv.gz (gzip CSV, because pyarrow is not installed; one long format, same columns in every file; extra columns src, w, n_pkts). Probabilities are saved for all re-run models; not for the rules, and not for the frozen external predictions, which are re-used as they are.\n\n## check_repro.py\n\n```\n" + open(O + "check_repro.log").read() + "```\n\nThe learning curve of DT, RF and MLP and the nested tuning of the five original models were not re-run.\n"
open(O + "SUMMARY_task0.md", "w").write(s0)
print("DONE")
