#!/usr/bin/env python3
"""Frozen external check. Methods are taken from eval_batchC.py itself (executed up to its evaluation loop).
usage (from stealth_scan_testbed_work): python3 scripts/eval_external.py ext_W30.csv"""
import sys, os
import numpy as np, pandas as pd

EXT = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "eval_batchC.py")).read()
head = src[:src.index('rows, cells = [], []')]
ns = {"__name__": "batchc"}
saved = sys.argv; sys.argv = ["eval_batchC.py", "data/batch_c_W30.csv", "--train-dir", "data"]
exec(compile(head, "eval_batchC.py", "exec"), ns); sys.argv = saved
train, batch_c, FEATS, rules, fit_predict, BASE = (ns[k] for k in ("train", "test", "FEATS", "rules", "fit_predict", "BASE"))
train = train[["label", "timing", "group"] + BASE]
batch_c = batch_c[["label", "timing", "group"] + BASE]

# labels by source address (table in old/README.md of the dataset)
TAB = {"SYN": {"nmap": 140, "unicornscan": 150, "hping3": 160}, "CONNECT": {"nmap": 142, "unicornscan": 152},
       "NULL": {"nmap": 143, "unicornscan": 153, "hping3": 162}, "XMAS": {"nmap": 144, "unicornscan": 154, "hping3": 163},
       "FIN": {"nmap": 145, "unicornscan": 156, "hping3": 164},
       "OOV_ACK": {"nmap": 146, "unicornscan": 157, "hping3": 165}, "OOV_WINDOW": {"nmap": 147},
       "OOV_MAIMON": {"nmap": 148}, "OOV_FULLXMAS": {"unicornscan": 155}}
BY_SRC = {f"192.168.181.{n}": (c, t) for c, m in TAB.items() for t, n in m.items()}

x = pd.read_csv(EXT, keep_default_na=False, na_values=[""])          # needs a 'src' column
x["cls"] = [BY_SRC.get(s, ("UNLABELLED", "-"))[0] for s in x.src]
x["tool"] = [BY_SRC.get(s, ("UNLABELLED", "-"))[1] for s in x.src]

timed = train.label.isin(ns["TIMED"])
T = {"T3+T4": train[(~timed) | train.timing.isin(["T3", "T4"])], "all_earlier": train,
     "all_own": pd.concat([train, batch_c], ignore_index=True)}
preds = []


def keep(method, feats, regime, seed, p):
    d = x[["src", "cls", "tool", "group", "n_pkts"]].copy()
    d["method"], d["features"], d["train"], d["seed"], d["pred"] = method, feats, regime, seed, np.asarray(p).astype(str)
    preds.append(d)


keep("rules", "-", "none", 0, rules(x))
for fname, fn in FEATS.items():
    for regime, tr in T.items():
        Xa = np.log1p(fn(tr).clip(lower=0).values.astype("float32")); Xb = np.log1p(fn(x).clip(lower=0).values.astype("float32"))
        sc = ns["StandardScaler"]().fit(Xa); Xtr, Xte = sc.transform(Xa), sc.transform(Xb)
        ytr = tr.label.values.astype(str)
        for name in ("DT", "RF", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"):
            for seed in (0, 1, 2):
                keep(name, fname, regime, seed, fit_predict(name, Xtr, ytr, Xte, seed))
            print(f"done {fname} {regime} {name}", flush=True)
            pd.concat(preds).to_csv("results/res_ext_pred.csv", index=False)

P = pd.concat(preds); P.to_csv("results/res_ext_pred.csv", index=False)
P["correct"] = (P.pred == P.cls).astype(float); P["flagged"] = (P.pred != "NORMAL").astype(float)
inv = P[~P.cls.str.startswith("OOV") & (P.cls != "UNLABELLED")]
key = ["train", "features", "method"]


def pooled(d, col):          # share over windows, averaged over seeds
    return d.groupby(key + ["seed"])[col].mean().groupby(key).mean()


S = pd.DataFrame({"correct_all": pooled(inv, "correct"), "flagged_all": pooled(inv, "flagged"),
                  "correct_no_hping_null": pooled(inv[~((inv.tool == "hping3") & (inv.cls == "NULL"))], "correct"),
                  "oov_flagged": pooled(P[P.cls.str.startswith("OOV")], "flagged")})
for t in ("nmap", "unicornscan", "hping3"):
    if (inv.tool == t).any(): S["correct_" + t] = pooled(inv[inv.tool == t], "correct")
S.to_csv("results/res_ext_summary.csv")
pd.set_option("display.width", 220)
print("\n=== windows by class and tool ===")
print(x.groupby(["cls", "tool"]).agg(windows=("n_pkts", "size"), sources=("src", "nunique"), packets_median=("n_pkts", "median"), concurrent_max=("n_src_concurrent", "max")).to_string())
print("\n=== summary (share of windows, mean over seeds) ===")
print(S.round(3).to_string())
print("\n=== rules: predictions by class ===")
r = P[P.method == "rules"]; print(pd.crosstab([r.cls, r.tool], r.pred).to_string())
print("DONE")
