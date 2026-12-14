import glob, os, collections
from scapy.all import rdpcap, wrpcap, Ether, IP, Raw
src = os.path.expanduser("~/pcaps2_hard")
bak = os.path.expanduser("~/pcaps2_hard_orig_T8")
for b in sorted(glob.glob(bak + "/*_T8_*.pcap")):
    pk = rdpcap(b)
    plain, frags = [], collections.defaultdict(list)
    for p in pk:
        if IP in p and (p[IP].flags.MF or p[IP].frag > 0):
            ip = p[IP]
            raw = bytes(ip)[ip.ihl * 4: ip.len]          # cut Ethernet padding
            frags[(ip.src, ip.dst, ip.id, ip.proto)].append((ip.frag * 8, raw, p))
        else:
            plain.append(p)
    done = 0
    for key, fl in frags.items():
        fl.sort(key=lambda x: x[0])
        buf = bytearray(); ok = True
        for off, raw, _ in fl:
            if off != len(buf): ok = False; break
            buf += raw
        if not ok: continue
        first = fl[0][2]
        n = Ether(src=first.src, dst=first.dst) / IP(src=key[0], dst=key[1], id=key[2], proto=key[3], ttl=first[IP].ttl) / Raw(bytes(buf))
        n = Ether(bytes(n)); n.time = float(first.time)
        plain.append(n); done += 1
    plain.sort(key=lambda x: float(x.time))
    wrpcap(src + "/" + os.path.basename(b), plain)
    print(os.path.basename(b), len(pk), "->", len(plain), "reassembled:", done)
