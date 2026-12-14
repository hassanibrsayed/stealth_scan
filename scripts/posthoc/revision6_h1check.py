"""Round 6, Task 1.2 (post hoc): H1 recall at 3-16 ports for fast scans (T3, T4) with and without the DECOY windows.
Reproduces Supplementary Table S9 first (five original models, count-based, trained on T3+T4, mean over models and seeds)."""
import pandas as pd, numpy as np
bc = pd.read_csv("results/revision/parts/batchC.csv.gz", keep_default_na=False, low_memory=False)
five = ["DT", "RF", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]
d = bc[(bc.regime == "T3+T4") & (bc.features == "count19") & bc.model.isin(five)].copy()
d["ports"] = pd.to_numeric(d.ports, errors="coerce"); d["ok"] = d.pred == d.label
def rec(df): return df.groupby(["model", "seed", "timing", "ports"]).ok.mean().groupby(["timing", "ports"]).mean().unstack().round(2)
variants = {"S9 definition: SYN, FIN, NULL, XMAS, DECOY, CONNECT": ["SYN", "FIN", "NULL", "XMAS", "DECOY", "CONNECT"],
            "SYN, FIN, NULL, XMAS only": ["SYN", "FIN", "NULL", "XMAS"],
            "SYN, FIN, NULL, XMAS, DECOY": ["SYN", "FIN", "NULL", "XMAS", "DECOY"],
            "DECOY only": ["DECOY"], "CONNECT only": ["CONNECT"]}
for name, labs in variants.items():
    x = d[d.label.isin(labs) & d.timing.isin(["T3", "T4"])]
    print("\n", name); print(rec(x).to_string())
    pooled = x.groupby(["model", "seed", "ports"]).ok.mean().groupby("ports").mean().round(2)
    print("   pooled T3+T4:", pooled.to_dict())
print("\n== without DECOY windows, CONNECT kept (S9 definition minus DECOY)")
x = d[d.label.isin(["SYN", "FIN", "NULL", "XMAS", "CONNECT"]) & d.timing.isin(["T3", "T4"])]
print(rec(x).to_string())
print("   pooled T3+T4:", x.groupby(["model", "seed", "ports"]).ok.mean().groupby("ports").mean().round(2).to_dict())
print("   by model, 3 ports, pooled T3+T4 (min, max):", x[x.ports == 3].groupby("model").ok.mean().round(2).agg(["min", "max"]).tolist())
x4 = d[d.label.isin(["SYN", "FIN", "NULL", "XMAS"]) & d.timing.isin(["T3", "T4"]) & (d.ports == 3)]
print("   stealth-only 3 ports by model:", x4.groupby("model").ok.mean().round(2).to_dict())
