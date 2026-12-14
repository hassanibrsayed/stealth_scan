"""Round 5: (a) packets per capture SYN vs FIN/NULL/XMAS at T6/T7; (b) dropped single-packet windows per condition;
(c) errors of RF, MLP and MLP-balanced on batch C, all-earlier normalised regime."""
import pandas as pd, numpy as np, os
D = "data/"
hard = pd.concat([pd.read_csv(D + f + "_W30.csv", keep_default_na=False).assign(file=f) for f in ("hard", "hard_b")], ignore_index=True)
print("== (a) packets per capture (sum over windows) and span, T5-T7, hard sessions")
x = hard[hard.timing.isin(["T5", "T6", "T7"]) & hard.label.isin(["SYN", "FIN", "NULL", "XMAS"])]
g = x.groupby(["timing", "label", "file", "group"]).n_pkts.sum().reset_index()
print(g.groupby(["timing", "label"]).n_pkts.agg(["mean", "min", "max", "count"]).round(2).unstack(0).to_string())
# ---------------- (b) dropped windows
H = os.path.expanduser("~/ph_raw/out/")
print("\n== (b) dropped windows (fewer than 2 packets) per condition")
rows = []
for f, coll in (("main", "first: main"), ("extra", "first: extra"), ("hard", "first: hard"), ("hard_b", "first: hard_b"), ("batch_c", "batch C")):
    k = pd.read_csv(H + f + "_W30_dropped.csv", keep_default_na=False); kept = pd.read_csv(D + f + "_W30.csv", keep_default_na=False)
    k["file"] = f; kept["file"] = f; rows.append((k, kept))
dr = pd.concat([a for a, _ in rows], ignore_index=True); kp = pd.concat([b for _, b in rows], ignore_index=True)
def cond(df):
    c = df.label.astype(str)
    t = df.timing.astype(str)
    refused = df.group.astype(str).str.startswith("BUSY_CR")
    c = np.where(df.label.isin(["SYN", "FIN", "NULL", "XMAS"]), "scan " + t, np.where(df.label == "DECOY", "DECOY " + t, np.where(df.label == "CONNECT", "CONNECT", np.where(refused, "BUSY refused-only", "BUSY/NORMAL"))))
    return c
for df in (dr, kp):
    df["coll"] = np.where(df.file == "batch_c", "batch C", "first collections"); df["cond"] = cond(df)
assert (dr.n_pkts == 1).all()
t = pd.DataFrame({"dropped": dr.groupby(["coll", "cond"]).size(), "kept": kp.groupby(["coll", "cond"]).size()}).fillna(0).astype(int)
t["dropped_share"] = (t.dropped / (t.dropped + t.kept)).round(3)
print(t.to_string()); print(t.groupby(level=0).sum()[["dropped", "kept"]])
print("packets in dropped windows (all 1):", len(dr))
t.reset_index().to_csv("results/revision5/dropped_windows_by_condition.csv", index=False)
# ---------------- (c) errors
print("\n== (c) batch C, all_earlier, norm14: windows wrong per model and seed")
p = pd.read_csv("results/revision/parts/batchC.csv.gz", keep_default_na=False, low_memory=False)
p = p[(p.regime == "all_earlier") & (p.features == "norm14") & p.model.isin(["RF", "MLP", "MLP-balanced"])]
p["wrong"] = p.pred != p.label
p["ref"] = p.group.astype(str).str.startswith("BUSY_CR")
print(p.groupby(["model", "seed"]).agg(n=("wrong", "size"), wrong=("wrong", "sum"), wrong_refused=("ref", lambda s: int((s & p.loc[s.index, "wrong"]).sum()))).to_string())
sets = {(m, s): set(g[g.wrong].window_id) for (m, s), g in p.groupby(["model", "seed"])}
base = sets[("RF", 0)]
print("all 9 error sets identical:", all(v == base for v in sets.values()), "| size", len(base))
w = p[(p.model == "RF") & (p.seed == 0) & p.wrong]
print("errors by true label/timing/group type:"); print(pd.crosstab([w.label, w.timing.astype(str)], w.pred).to_string())
print("refused-only windows among errors:", int(w.ref.sum()), "| non-refused errors:", int((~w.ref).sum()))
print(w[~w.ref][["group", "label", "timing", "pred", "n_pkts"]].to_string())
