import pandas as pd
RAT=['syn','fin','rst','ack','psh','urg','n_null','n_xmas','n_fin_only','n_syn_only','n_sports']
for f in ['main_W30.csv','extra_W30.csv','hard_W30.csv','hard_b_W30.csv']:
    d=pd.read_csv(f,keep_default_na=False,na_values=[''])
    o=pd.DataFrame({'r_'+c:d[c]/d['n_pkts'] for c in RAT})
    for c in ['ports_per_pkt','avg_pkt_size','n_src_concurrent','label','timing','group']: o[c]=d[c]
    o.to_csv('sf/'+f,index=False)
print([c for c in o.columns])
