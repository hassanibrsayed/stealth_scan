import pandas as pd, numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
d=pd.concat([pd.read_csv(f,keep_default_na=False,na_values=['']) for f in ['main_W30.csv','extra_W30.csv','hard_W30.csv','hard_b_W30.csv']],ignore_index=True)
d['label']=d.label.replace({'BUSY':'NORMAL'}); F=[c for c in d.columns if c not in('label','timing','group')]
m=DecisionTreeClassifier(random_state=0,class_weight='balanced').fit(d[F],d.label)
print('full-data tree: depth',m.get_depth(),'leaves',m.get_n_leaves(),'train acc',round(m.score(d[F],d.label),4))
print(export_text(m,feature_names=F,decimals=3))
print('duplicate feature vectors with conflicting labels:',int((d.groupby(F).label.nunique()>1).sum()))
