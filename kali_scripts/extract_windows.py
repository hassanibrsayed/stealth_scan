#!/usr/bin/env python3
# Window-level features at the DEFENDER (target) side. Env: W (sec, default 30), PCAPS
import glob, os, csv, statistics as st
from collections import defaultdict, Counter
from scapy.all import PcapReader, IP, TCP

TARGET = '10.0.10.20'
W = float(os.environ.get('W', 30)); MINPKT = int(os.environ.get('MINPKT', 2))
src_dir = os.environ.get('PCAPS', os.path.expanduser('~/pcaps2'))
out = os.path.expanduser('~/windows_W%d.csv' % int(W))
cols = ['n_pkts','n_dports','n_sports','syn','fin','rst','ack','psh','urg',
        'n_null','n_xmas','n_fin_only','n_syn_only','avg_pkt_size','mean_iat','std_iat',
        'pkts_per_s','rep_rst','rep_synack','rep_total','n_src_concurrent',
        'ports_per_pkt','label','timing','group']
rows = []
def new(): return {'ts': [], 'sz': [], 'dp': set(), 'sp': set(), 'f': Counter(), 'rep': Counter()}
for f in sorted(glob.glob(src_dir + '/*.pcap')):
    name = os.path.basename(f)[:-5]; parts = name.split('_')
    label = parts[0]; timing = parts[1] if label != 'NORMAL' else 'NA'
    win = defaultdict(new); srcs = defaultdict(set); t0 = None
    for p in PcapReader(f):
        if IP not in p or TCP not in p: continue
        ip, tc = p[IP], p[TCP]; t = float(p.time); fl = int(tc.flags)
        if t0 is None: t0 = t
        w = int((t - t0) // W)
        if ip.dst == TARGET:
            d = win[(ip.src, w)]; srcs[w].add(ip.src)
            d['ts'].append(t); d['sz'].append(len(p)); d['dp'].add(tc.dport); d['sp'].add(tc.sport)
            for k, v in (('fin',1),('syn',2),('rst',4),('psh',8),('ack',16),('urg',32)):
                if fl & v: d['f'][k] += 1
            if fl == 0: d['f']['null'] += 1
            if fl & 0x29 == 0x29: d['f']['xmas'] += 1
            if fl == 1: d['f']['fin_only'] += 1
            if fl == 2: d['f']['syn_only'] += 1
        elif ip.src == TARGET:
            d = win[(ip.dst, w)]; d['rep']['total'] += 1
            if fl & 4: d['rep']['rst'] += 1
            if fl & 0x12 == 0x12: d['rep']['synack'] += 1
    for (src, w), d in win.items():
        n = len(d['ts'])
        if n < MINPKT: continue
        ts = sorted(d['ts']); iats = [b - a for a, b in zip(ts, ts[1:])]
        c, r = d['f'], d['rep']
        rows.append([n, len(d['dp']), len(d['sp']), c['syn'], c['fin'], c['rst'], c['ack'], c['psh'], c['urg'],
                     c['null'], c['xmas'], c['fin_only'], c['syn_only'], sum(d['sz'])/n,
                     (st.mean(iats) if iats else 0), (st.pstdev(iats) if len(iats) > 1 else 0),
                     n / W, r['rst'], r['synack'], r['total'], len(srcs[w]), len(d['dp']) / n,
                     label, timing, name])
with open(out, 'w', newline='') as fh:
    wr = csv.writer(fh); wr.writerow(cols); wr.writerows(rows)
print('windows:', len(rows), '->', out); print(Counter(r[-3] for r in rows))
