import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
fs = ["main_W30.csv", "extra_W30.csv", "hard_W30.csv"]
df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in fs], ignore_index=True)
df["label"] = df["label"].replace({"BUSY": "NORMAL"})
cl = sorted(df.label.unique()); ci = {c: i for i, c in enumerate(cl)}
y = df.label.map(ci).values; g = df.group.values
cols = [c for c in df.columns if c not in ("label", "timing", "group") and not c.startswith("rep_")]
X = np.log1p(df[cols].clip(lower=0).values.astype("float32"))
pred = np.full(len(df), -1)
for seed in range(3):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        m = RandomForestClassifier(300, random_state=seed, n_jobs=-1).fit(sc.transform(X[tr]), y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
        p = m.predict(sc.transform(X[te]))
        pred[te] = p if seed == 0 else pred[te]   # keep seed 0 for the matrix
mk = (df.timing == "T8").values
print("T8 windows:", mk.sum())
print("rows = true, cols = predicted (RF, seed 0)")
print(pd.DataFrame(confusion_matrix(y[mk], pred[mk], labels=range(len(cl))), index=cl, columns=cl).to_string())
pd.set_option("display.width", 220)
print("\nmean features: T8 vs same scan type at T3 (log-free)")
show = ["n_pkts", "n_dports", "syn", "fin", "rst", "ack", "psh", "urg", "n_null", "n_xmas", "n_fin_only", "n_syn_only", "avg_pkt_size", "pkts_per_s"]
for lab in ["FIN", "NULL", "XMAS", "SYN"]:
    a = df[(df.label == lab) & (df.timing == "T8")][show].mean().round(1)
    b = df[(df.label == lab) & (df.timing == "T3")][show].mean().round(1)
    print(lab, "\n T8:", a.to_dict(), "\n T3:", b.to_dict())
print("\nT8 windows per group:\n", df[mk].groupby("group").size().to_string())
