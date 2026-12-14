"""Round 5 (post hoc data checks): n_src_concurrent; refused-only vs connect windows; Table 3 notes; T5 windows per capture."""
import pandas as pd, numpy as np
D = "data/"
files = ["main", "extra", "hard", "hard_b", "batch_c"]
fr = {f: pd.read_csv(D + f + "_W30.csv", keep_default_na=False) for f in files}
print("== n_src_concurrent by class and file")
allw = pd.concat([d.assign(file=f) for f, d in fr.items()], ignore_index=True)
print(pd.crosstab([allw.file, allw.label], allw.n_src_concurrent).to_string())
print("DECOY always 6:", set(allw[allw.label == "DECOY"].n_src_concurrent), "| others:", set(allw[allw.label != "DECOY"].n_src_concurrent))
print("\n== extra composition (Table 3 note)"); print(fr["extra"].label.value_counts().to_string())
print("\n== windows per capture, scan classes, by file/timing")
for f in ("main", "hard", "hard_b"):
    d = fr[f]; d = d[d.label.isin(["SYN", "FIN", "NULL", "XMAS"])]
    g = d.groupby(["label", "timing", "group"]).size().rename("w").reset_index()
    print(f); print(g.groupby(["timing", "label"]).agg(captures=("group", "nunique"), windows=("w", "sum"), mean_w=("w", "mean")).unstack().to_string())
print("\n== batch C: windows per capture, T5, by ports")
b = fr["batch_c"]
b["ports"] = pd.to_numeric(b.group.str.extract(r"_n(\d+)r\d+$")[0])
t5 = b[(b.timing == "T5") & b.label.isin(["SYN", "FIN", "NULL", "XMAS"])]
g = t5.groupby(["ports", "group"]).agg(w=("n_pkts", "size"), pk=("n_pkts", "sum")).reset_index()
print(g.groupby("ports").agg(captures=("group", "nunique"), windows=("w", "sum"), win_per_cap=("w", "mean"), pkts_per_cap=("pk", "mean")).to_string())
print("median packets per window by ports:", t5.groupby("ports").n_pkts.median().to_dict())
print("share of captures with a single window:", g.assign(one=g.w == 1).groupby("ports").one.mean().to_dict())
print("\n== refused-only vs connect (batch C)")
ref = b[b.group.str.startswith("BUSY_CR")]; con = b[b.label == "CONNECT"].copy(); mix = b[b.group.str.startswith("BUSY_CH")]
for name, d in (("refused-only", ref), ("connect scans (all batch C)", con), ("mixed BUSY", mix)):
    print(name, "windows", len(d), "captures", d.group.nunique())
    for c in ("n_pkts", "n_dports", "ports_per_pkt"):
        print("  ", c, d[c].astype(float).describe(percentiles=[.1, .5, .9])[["min", "10%", "50%", "90%", "max"]].round(3).to_dict())
con["ports"] = con.group.str.extract(r"_n(\d+)r\d+$")[0].astype(int)
print(con.groupby("ports").agg(n=("n_pkts", "size"), ppp_med=("ports_per_pkt", "median"), ppp_min=("ports_per_pkt", "min"), ppp_max=("ports_per_pkt", "max"), npk=("n_pkts", "median"), ndp=("n_dports", "median")).round(3).to_string())
print("overlap: refused ports_per_pkt max =", round(ref.ports_per_pkt.max(), 3), "| connect min =", round(con.ports_per_pkt.min(), 3))
