#!/usr/bin/env python3
"""Hand-written rule baseline (no training). Applied in order; fractions are per packet in the window.
Thresholds: majority (0.5) for flag fractions; n_src_concurrent>3, avg size>66 bytes and distinct-source-port fraction>0.5
(OS connect() vs Nmap raw SYN) were chosen with knowledge of the data -> post hoc."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
df=pd.concat([pd.read_csv(f,keep_default_na=False,na_values=['']) for f in ['main_W30.csv','extra_W30.csv','hard_W30.csv','hard_b_W30.csv']],ignore_index=True)
df['label']=df.label.replace({'BUSY':'NORMAL'})
n=df.n_pkts
def f(c): return df[c]/n
pred=np.select([df.n_src_concurrent>3, f('n_null')>0.5, f('n_xmas')>0.5, f('n_fin_only')>0.5, f('ack')>0.5,
                (f('syn')>0.5)&(f('n_sports')>0.5)&(df.avg_pkt_size>66), f('syn')>0.5],
               ['DECOY','NULL','XMAS','FIN','NORMAL','CONNECT','SYN'], default='NORMAL')
y=df.label.values.astype(str); tm=df.timing.astype(str).values; gr=df.group.values
cls=['CONNECT','DECOY','FIN','NORMAL','NULL','SYN','XMAS']
print('all windows: macro-F1',round(f1_score(y,pred,average='macro'),4),'acc',round(accuracy_score(y,pred),4),'errors',int((y!=pred).sum()),'of',len(y))
print({c:round(float(v),3) for c,v in zip(cls,f1_score(y,pred,labels=cls,average=None))})
print(pd.crosstab(y,pred).to_string())
timed=np.isin(y,['SYN','FIN','NULL','XMAS','DECOY']); ms=[]; rec={}
for seed in (0,1,2):
    rng=np.random.RandomState(seed); ug=np.unique(gr[~timed]); rng.shuffle(ug); gtr=set(ug[:len(ug)//2])
    tr=np.where(timed,np.isin(tm,['T3','T4']),np.isin(gr,list(gtr))); te=~tr
    ms.append(f1_score(y[te],pred[te],labels=np.unique(y[te]),average='macro',zero_division=0))
for c in ['T1','T2','T3','T4','T5','T6','T7','T8','T9']:
    i=timed&(tm==c); rec[c]=round(float((pred[i]==y[i]).mean()),3)
print('cross-condition test sets: macro-F1',round(float(np.mean(ms)),3)); print('scan recall by condition',rec)
i=y=='NORMAL'; print('FPR on all NORMAL windows',round(float((pred[i]!='NORMAL').mean()),4))
