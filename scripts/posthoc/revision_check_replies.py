#!/usr/bin/env python3
"""Where did the target's replies to spoofed (decoy) addresses go? Reads the raw captures made on the target's eth0.
For every capture: ARP requests of the target for 10.0.10.1, ARP replies that claim 10.0.10.1, and TCP packets sent by the
target to an address other than the attacker (10.0.10.100).  usage: check_replies.py PCAP_DIR [PCAP_DIR ...]"""
import glob, os, struct, sys
from collections import Counter

ip = lambda b: ".".join(map(str, b))
T, A, G = "10.0.10.20", "10.0.10.100", "10.0.10.1"


def packets(path):
    b = open(path, "rb").read()
    e = {b"\xd4\xc3\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">", b"\x4d\x3c\xb2\xa1": "<", b"\xa1\xb2\x3c\x4d": ">"}[b[:4]]
    assert struct.unpack(e + "I", b[20:24])[0] & 0xffff == 1, "not Ethernet"
    o = 24
    while o + 16 <= len(b):
        inc = struct.unpack(e + "IIII", b[o:o + 16])[2]; o += 16
        yield b[o:o + inc]; o += inc


tot = Counter(); per_group = {}
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/*.pcap")):
        name = os.path.basename(f)[:-5]; kind = "DECOY" if name.startswith("DECOY") else "other"
        c = per_group.setdefault((os.path.basename(d), kind), Counter()); c["captures"] += 1
        has_req = False; srcs = set()
        for p in packets(f):
            if len(p) < 34: continue
            et = struct.unpack("!H", p[12:14])[0]
            if et == 0x0806 and len(p) >= 42:
                op = struct.unpack("!H", p[20:22])[0]; spa, tpa = ip(p[28:32]), ip(p[38:42])
                if op == 1 and spa == T and tpa == G: c["arp_requests_for_gateway"] += 1; has_req = True
                if op == 2 and spa == G: c["ARP_REPLIES_FROM_GATEWAY"] += 1
            elif et == 0x0800 and p[23] == 6:
                s, t = ip(p[26:30]), ip(p[30:34])
                if s == T and t != A: c["tcp_from_target_to_others"] += 1
                if t == T and s != A: srcs.add(s)
        if kind == "DECOY":
            c["captures_with_arp_request"] += has_req; c["spoofed_source_addresses"] += len(srcs)
for k, v in per_group.items():
    print(k, dict(v))
