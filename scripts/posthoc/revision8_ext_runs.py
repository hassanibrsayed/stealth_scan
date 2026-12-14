"""Round 8: list the existing per-run values of the external check (no new analysis): rules and two learned models."""
import pandas as pd
r = pd.read_csv("results/revision/external_per_run.csv", keep_default_na=False)
e = pd.read_csv("data/ext_W30.csv", keep_default_na=False)
print(e.columns.tolist()); 
m = e[["src", "timing"]].drop_duplicates().rename(columns={"timing": "tool"})
print(len(m))
x = r.merge(m, on="src", how="left", suffixes=("", "_e"))
print(x.groupby(["regime", "features", "model"]).size().head(3))
rules = x[x.model == "rules"].groupby(["tool", "label"])[["windows", "share_correct", "detected", "typed_majority"]].mean().round(3)
print(rules.to_string())
for reg, feat in (("all_earlier", "norm14"), ("all_earlier", "count19")):
    s = x[(x.regime == reg) & (x.features == feat) & (x.model.isin(["RF", "DT"]))].groupby(["model", "tool", "label"]).share_correct.mean().round(2).unstack(0)
    print(reg, feat); print(s.to_string())
