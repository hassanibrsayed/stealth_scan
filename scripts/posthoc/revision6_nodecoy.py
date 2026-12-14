#!/usr/bin/env python3
"""Round 6, Task 1 (post hoc): macro-F1 over the classes other than DECOY, from the saved predictions.
Definition: drop the windows whose TRUE class is DECOY; average F1 over the classes present among the remaining true labels
(CONNECT, FIN, NORMAL, NULL, SYN, XMAS); predictions of DECOY for non-decoy windows count as errors of the true class.
The published macro-F1 (all classes, sklearn default) is recomputed first and compared with the published tables."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
P = "results/revision/parts/"
rd = lambda f: pd.read_csv(P + f + ".csv.gz", keep_default_na=False, low_memory=False)
cross, tuned, bc = rd("cross"), rd("cross_tuned"), rd("batchC")
MODELS = ["DT", "RF", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn", "XGBoost", "MLP-balanced", "rules"]


def both(g):
    full = f1_score(g.label, g.pred, average="macro", zero_division=0)
    h = g[g.label != "DECOY"]
    labs = sorted(h.label.unique())
    nd = f1_score(h.label, h.pred, labels=labs, average="macro", zero_division=0)
    return pd.Series(dict(full=full, nodecoy=nd))


def table(d, keys):
    r = d.groupby(keys + ["seed"]).apply(both, include_groups=False).reset_index()
    m = r.groupby(keys)[["full", "nodecoy"]].mean()
    lo = r.groupby(keys)["nodecoy"].min(); hi = r.groupby(keys)["nodecoy"].max()
    m["nd_min"], m["nd_max"] = lo, hi
    return m.round(3)


out = {}
c = cross.copy(); c["feat"] = c.features
out["cross_default"] = table(c, ["features", "model"])      # Table 5 (count19, norm14) and rules
out["cross_tuned"] = table(tuned, ["features", "model"])    # Table 4
out["batchC"] = table(bc, ["regime", "features", "model"])  # Table 6
for k, v in out.items():
    print("\n==", k); print(v.to_string())
pd.concat({k: v.reset_index() for k, v in out.items()}).reset_index(level=0).rename(columns={"level_0": "table"}).to_csv("results/revision6/nodecoy_macroF1.csv", index=False)
