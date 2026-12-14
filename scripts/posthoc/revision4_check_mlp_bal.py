"""Round 4, item 10: macro-F1 of the balanced-weight MLP vs the unweighted MLP (cross-condition and batch C, both feature sets)."""
import pandas as pd
from sklearn.metrics import f1_score
for part in ("cross", "batchC"):
    d = pd.read_csv(f"results/revision/parts/{part}.csv.gz", keep_default_na=False)
    print(part, "models:", sorted(d.model.unique()), "regimes:", sorted(d.regime.unique()), "features:", sorted(d.features.unique()))
    mods = [m for m in d.model.unique() if m.startswith("MLP")]
    rows = []
    for (reg, feat, m, seed), g in d[d.model.isin(mods)].groupby(["regime", "features", "model", "seed"]):
        rows.append(dict(part=part, regime=reg, features=feat, model=m, seed=seed, f1=f1_score(g.label, g.pred, average="macro")))
    r = pd.DataFrame(rows)
    piv = r.pivot_table(index=["regime", "features", "seed"], columns="model", values="f1")
    print(piv.round(4).to_string())
    mean = r.groupby(["regime", "features", "model"]).f1.mean().unstack()
    print("mean over seeds:\n", mean.round(4).to_string())
    other = [c for c in mean.columns if c != "MLP"]
    for c in other:
        print(f"{part}: max |mean diff| {c} vs MLP = {(mean[c]-mean['MLP']).abs().max():.4f}; max |per-seed diff| = {(piv[c]-piv['MLP']).abs().max():.4f}")
