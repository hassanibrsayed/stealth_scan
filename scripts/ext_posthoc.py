import sys, collections, pandas as pd
W = '/mnt/c/MUC materials/Al Alamin University/cyber forensics/digital forencies/reserch papers/stealth_scan_testbed_work'
P = pd.read_csv(W + '/results/res_ext_pred.csv', keep_default_na=False, na_values=[""])
P = P[~P.cls.str.startswith('OOV') & (P.cls != 'UNLABELLED')].copy()
P['correct'] = (P.pred == P.cls).astype(float)
k = ['train', 'features', 'method']
run = P.groupby(k + ['seed', 'cls', 'tool'])['correct'].mean().groupby(k + ['seed']).agg(['mean', 'size']).groupby(k).mean()
print(run.round(3).to_string())
r = P[P.method == 'rules'].groupby(['cls', 'tool'])['correct'].mean(); print('\nrules per run\n', r.round(3).to_string(), '\nruns:', len(r), 'fully correct:', int((r == 1).sum()))
sys.path.insert(0, W + '/scripts/shim')
from scapy.all import PcapReader, IP, TCP
c = collections.Counter()
for f in ('hping3', 'unicornscan', 'nmap'):
    for p in PcapReader(W + f'/../external_probing/{f}.pcapng'):
        if IP in p and TCP in p and p[IP].dst == '192.168.181.1' and p[IP].src == '192.168.181.162':
            c[(f, hex(p[TCP].flags))] += 1
print('\nflags sent by .162 (hping3 -Y):', dict(c))
