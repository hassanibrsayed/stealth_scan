#!/usr/bin/env python3
"""Ground rule 5: compare macro-F1 of the saved predictions with the published result files, split by split."""
import glob
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[""], low_memory=False)


def scores(part, keys):
    d = rd(f"results/revision/parts/{part}.csv.gz")
    return d.groupby(keys).apply(lambda s: f1_score(s.label, s.pred, labels=np.unique(s.label), average="macro", zero_division=0),
                                 include_groups=False)


def compare(name, new, old):
    j = pd.concat([new.rename("new"), old.rename("published")], axis=1, join="inner")
    d = (j.new - j.published).abs()
    print(f"{name}: compared {len(j)} of {len(old)} published values | identical (<1e-9): {(d < 1e-9).sum()} | max |diff| {d.max() if len(j) else float('nan'):.4f}")
    if len(j) and (d >= 1e-9).any():
        m = j[d >= 1e-9].groupby(level=list(range(j.index.nlevels - 1)) if name.startswith("in") else j.index.names).mean()
        print(j[d >= 1e-9].sort_values("new").head(12).round(4).to_string())


have = lambda p: len(glob.glob(f"results/revision/parts/{p}.done")) == 1
for kind, f, fset in (("count19", "results/res_v3.csv", "no_rep"), ("all22", "results/res_v3.csv", "all"),
                      ("no_src", "results/res_v3.csv", "no_rep_no_src"), ("norm14", "results/scale_free/res_sf.csv", "no_rep")):
    if have("indist_" + kind):
        o = rd(f); o = o[o.fset == fset].set_index(["model", "seed", "fold"]).macro_f1
        n = scores("indist_" + kind, ["model", "seed", "fold"])
        compare("in-distribution " + kind, n, o)
        print("   mean over 15 splits, published vs rerun:")
        print(pd.concat([o.groupby("model").mean().rename("published"), n.groupby("model").mean().rename("rerun")], axis=1).round(4).to_string())
if have("cross"):
    for kind, f in (("count19", "results/res_v3_cross.csv"), ("norm14", "results/scale_free/res_sf_cross.csv")):
        d = rd("results/revision/parts/cross.csv.gz"); d = d[d.features == kind]
        n = d.groupby(["model", "seed"]).apply(lambda s: f1_score(s.label, s.pred, labels=np.unique(s.label), average="macro", zero_division=0), include_groups=False)
        o = rd(f).set_index(["model", "seed"]).macro_f1
        compare("cross " + kind, n, o)
        print(pd.concat([o.groupby("model").mean().rename("published"), n.groupby("model").mean().rename("rerun")], axis=1).round(3).to_string())
if have("cross_tuned"):
    n = scores("cross_tuned", ["model", "seed"]); o = rd("results/res_tuned_v3_cross.csv").set_index(["model", "seed"]).macro_f1
    compare("cross tuned (published configurations)", n, o)
    print(pd.concat([o.groupby("model").mean().rename("published"), n.groupby("model").mean().rename("rerun")], axis=1).round(3).to_string())
if have("batchC"):
    d = rd("results/revision/parts/batchC.csv.gz"); d["features"] = d.features.replace({"norm14": "scalefree14"})
    k = ["regime", "features", "model", "seed"]
    n = d.groupby(k).apply(lambda s: f1_score(s.label, s.pred, labels=np.unique(s.label), average="macro", zero_division=0), include_groups=False)
    o = rd("results/res_c_summary.csv").rename(columns={"train": "regime", "method": "model"}).set_index(k).macro_f1
    compare("batch C (frozen)", n, o)
