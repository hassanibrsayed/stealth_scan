import pandas as pd
a=pd.read_csv("results/res_ext_pred.csv"); print(a.columns.tolist(), len(a)); print(a.head(3).to_string())
for f in ["results/revision/parts/external.csv.gz"]:
    b=pd.read_csv(f); print(b.columns.tolist(), len(b)); print(b.head(3).to_string())
    for c in b.columns:
        if b[c].nunique()<30: print(c, b[c].unique()[:30])
