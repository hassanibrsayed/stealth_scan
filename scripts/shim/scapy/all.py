"""Minimal stand-in for the three scapy names used by extract_windows.py (PcapReader, IP, TCP).
Reads classic pcap and pcapng; Ethernet (incl. VLAN), Linux SLL and raw IP. Standard library only."""
import struct
from types import SimpleNamespace
class IP: pass
class TCP: pass
class _Pkt:
    def __init__(self, t, data, ip, tcp):
        self.time, self._n, self._l = t, len(data), {}
        if ip is not None: self._l[IP] = ip
        if tcp is not None: self._l[TCP] = tcp
    def __contains__(self, k): return k in self._l
    def __getitem__(self, k): return self._l[k]
    def __len__(self): return self._n
def _decode(link, b):
    if link == 1:
        if len(b) < 14: return None, None
        et, o = struct.unpack("!H", b[12:14])[0], 14
        while et in (0x8100, 0x88a8) and len(b) >= o + 4:
            et, o = struct.unpack("!H", b[o+2:o+4])[0], o + 4
    elif link == 113:
        if len(b) < 16: return None, None
        et, o = struct.unpack("!H", b[14:16])[0], 16
    elif link in (101, 228, 12):
        et, o = 0x0800, 0
    else:
        raise ValueError("unsupported link type %d" % link)
    if et != 0x0800 or len(b) < o + 20 or b[o] >> 4 != 4: return None, None
    ihl = (b[o] & 15) * 4; total = struct.unpack("!H", b[o+2:o+4])[0]
    frag = struct.unpack("!H", b[o+6:o+8])[0] & 0x1fff
    ip = SimpleNamespace(src=".".join(map(str, b[o+12:o+16])), dst=".".join(map(str, b[o+16:o+20])))
    if b[o+9] != 6 or frag: return ip, None
    seg = b[o+ihl: o+total] if total else b[o+ihl:]
    if len(seg) < 20: return ip, None
    sport, dport = struct.unpack("!HH", seg[:4])
    return ip, SimpleNamespace(sport=sport, dport=dport, flags=((seg[12] & 1) << 8) | seg[13])
def _classic(b):
    e, div = {b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6), b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9)}[b[:4]]
    link = struct.unpack(e + "I", b[20:24])[0] & 0xffff; o = 24
    while o + 16 <= len(b):
        s, u, inc, _ = struct.unpack(e + "IIII", b[o:o+16]); o += 16
        assert o + inc <= len(b), "truncated capture"
        yield s + u / div, link, b[o:o+inc]; o += inc
def _ng(b):
    o, e, ifs = 0, "<", []
    while o + 12 <= len(b):
        if b[o:o+4] == b"\x0a\x0d\x0d\x0a":
            e = "<" if b[o+8:o+12] == b"\x4d\x3c\x2b\x1a" else ">"; ifs = []
        typ, ln = struct.unpack(e + "II", b[o:o+8])
        assert ln >= 12 and o + ln <= len(b), "truncated pcapng block"
        body = b[o+8:o+ln-4]
        if typ == 1:
            link = struct.unpack(e + "H", body[:2])[0]; res = 1e-6; p = 8
            while p + 4 <= len(body):
                code, l = struct.unpack(e + "HH", body[p:p+4])
                if code == 0: break
                if code == 9:
                    v = body[p+4]; res = 2.0 ** -(v & 127) if v & 128 else 10.0 ** -v
                p += 4 + (l + 3) // 4 * 4
            ifs.append((link, res))
        elif typ == 6:
            i, hi, lo, cap, _ = struct.unpack(e + "IIIII", body[:20])
            yield ((hi << 32) | lo) * ifs[i][1], ifs[i][0], body[20:20+cap]
        elif typ in (2, 3):
            raise ValueError("unsupported pcapng packet block type %d" % typ)
        o += ln
def PcapReader(path):
    b = open(path, "rb").read()
    gen = _ng(b) if b[:4] == b"\x0a\x0d\x0d\x0a" else _classic(b)
    for t, link, data in gen:
        ip, tcp = _decode(link, data)
        yield _Pkt(t, data, ip, tcp)
