"""Round 5: why do SYN captures at T6/T7 give fewer retained windows than FIN/NULL/XMAS (hard sessions)?"""
import pandas as pd, os
H = os.path.expanduser("~/ph_raw/out/")
out = []
for f in ("hard", "hard_b"):
    k = pd.read_csv(f"data/{f}_W30.csv", keep_default_na=False).assign(kind="kept")
    d = pd.read_csv(H + f + "_W30_dropped.csv", keep_default_na=False).assign(kind="dropped")
    out.append(k[["group", "label", "timing", "n_pkts", "kind"]]); out.append(d[["group", "label", "timing", "n_pkts", "kind"]])
a = pd.concat(out, ignore_index=True)
a = a[a.timing.isin(["T6", "T7"]) & a.label.isin(["SYN", "FIN", "NULL", "XMAS"])]
print("windows (all, before the 2-packet rule) per capture, by timing/label:")
print(a.groupby(["timing", "label", "group"]).size().groupby(["timing", "label"]).mean().unstack().round(2).to_string())
print("\nretained windows per capture:")
print(a[a.kind == "kept"].groupby(["timing", "label", "group"]).size().groupby(["timing", "label"]).mean().unstack().round(2).to_string())
print("\npacket counts of all windows (kept+dropped), distribution:")
print(a.groupby(["timing", "label"]).n_pkts.apply(lambda s: s.value_counts().sort_index().to_dict()).to_string())
