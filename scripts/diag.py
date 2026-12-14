import numpy as np, pandas as pd, warnings
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
df=pd.concat([pd.read_csv(f,keep_default_na=False,na_values=['']) for f in ['main_W30.csv','extra_W30.csv','hard_W30.csv','hard_b_W30.csv']],ignore_index=True)
df['label']=df.label.replace({'BUSY':'NORMAL'})
timed=df.label.isin(['SYN','FIN','NULL','XMAS','DECOY']).values
s=df[timed&(df.label!='DECOY')]
print('packets per window, non-decoy scans:'); print(s.groupby('timing').n_pkts.quantile([0,.1,.5,.9,1]).unstack().round(0).to_string())
y=df.label.values.astype(str); tm=df.timing.astype(str).values; gr=df.group.values
base=[c for c in df.columns if c not in ('label','timing','group') and not c.startswith('rep_')]
r=df.copy(); n=r.n_pkts
for c in ['syn','fin','rst','ack','psh','urg','n_null','n_xmas','n_fin_only','n_syn_only','n_dports','n_sports']: r['r_'+c]=r[c]/n
ratio=['r_'+c for c in ['syn','fin','rst','ack','psh','urg','n_null','n_xmas','n_fin_only','n_syn_only','n_dports','n_sports']]
SETS={'original 19':df[base].values.astype('float32'),
      'scale-free (ratios+size+n_src)':r[ratio+['ports_per_pkt','avg_pkt_size','n_src_concurrent']].values.astype('float32'),
      'original+ratios':r[base+ratio].values.astype('float32')}
for name,M in SETS.items():
    X=np.log1p(np.clip(M,0,None)); out={}; fpr=[]
    for seed in (0,1,2):
        rng=np.random.RandomState(seed); ug=np.unique(gr[~timed]); rng.shuffle(ug); neg=np.isin(gr,ug[:len(ug)//2])
        tr=np.where(np.where(timed,np.isin(tm,['T3','T4']),neg))[0]
        sc=StandardScaler().fit(X[tr]); m=RandomForestClassifier(300,random_state=seed,n_jobs=-1).fit(sc.transform(X[tr]),y[tr],sample_weight=compute_sample_weight('balanced',y[tr]))
        for c in ['T1','T2','T5','T6','T7','T8','T9']:
            i=np.where(timed&(tm==c))[0]; out.setdefault(c,[]).append((m.predict(sc.transform(X[i]))==y[i]).mean())
        i=np.where(~timed&~neg&(y=='NORMAL'))[0]; fpr.append((m.predict(sc.transform(X[i]))!='NORMAL').mean())
    print('\nRF train T3+T4 only |',name,'| recall:',{k:round(float(np.mean(v)),3) for k,v in out.items()},'| FPR normal:',round(float(np.mean(fpr)),3))
