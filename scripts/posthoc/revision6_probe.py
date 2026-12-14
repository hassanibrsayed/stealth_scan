import pandas as pd
for f in ("cross", "cross_tuned", "batchC"):
    d = pd.read_csv(f"results/revision/parts/{f}.csv.gz", keep_default_na=False, low_memory=False)
    print(f, d.shape, d.columns[:16].tolist())
    for c in ("experiment", "regime", "features", "model", "seed", "fold"): print("  ", c, sorted(d[c].astype(str).unique())[:12])
    print("   labels", sorted(d.label.unique()), "| n per model/regime/feat/seed (min,max):", d.groupby(["regime","features","model","seed"]).size().agg(["min","max"]).tolist())
