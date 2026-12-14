#!/usr/bin/env python3
import glob, os, csv
from collections import Counter
from scapy.all import PcapReader, IP, TCP

FLAGS = {'FIN':0x01,'SYN':0x02,'RST':0x04,'PSH':0x08,'ACK':0x10,'URG':0x20}
home = os.path.expanduser('~')
src_dir = os.environ.get('PCAPS', home + '/pcaps')
out = home + '/features.csv'
cols = ['src_port','dst_port','avg_pkt_size','avg_iat','syn','fin','rst','ack','psh','urg',
        'label','timing','group']
rows = []
for f in sorted(glob.glob(src_dir + '/*.pcap')):
    name = os.path.basename(f)[:-5]
    parts = name.split('_')
    label = parts[0]
    timing = parts[1] if label != 'NORMAL' else 'NA'
    flows = {}
    for p in PcapReader(f):
        if IP not in p or TCP not in p:
            continue
        ip, t = p[IP], p[TCP]
        a, b = (ip.src, t.sport), (ip.dst, t.dport)
        key = (a, b) if (a, b) in flows else ((b, a) if (b, a) in flows else (a, b))
        fl = flows.setdefault(key, {'sport': t.sport, 'dport': t.dport,
                                    'sizes': [], 'ts': [], 'c': Counter()})
        fl['sizes'].append(len(p))
        fl['ts'].append(float(p.time))
        fl_flags = int(t.flags)
        for k, v in FLAGS.items():
            if fl_flags & v:
                fl['c'][k] += 1
    for fl in flows.values():
        ts = fl['ts']
        iat = (sum(b - a for a, b in zip(ts, ts[1:])) / (len(ts) - 1)) if len(ts) > 1 else 0.0
        rows.append([fl['sport'], fl['dport'], sum(fl['sizes']) / len(fl['sizes']), iat,
                     fl['c']['SYN'], fl['c']['FIN'], fl['c']['RST'], fl['c']['ACK'],
                     fl['c']['PSH'], fl['c']['URG'], label, timing, name])
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(cols); w.writerows(rows)
print('flows:', len(rows), '->', out)
print(Counter(r[10] for r in rows))
