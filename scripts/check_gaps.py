import glob, os, re, sys, datetime as dt
import struct
def times(f):
    b = open(f, "rb").read()
    magic = b[:4]
    e, div = {b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6), b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9)}[magic]
    o, out = 24, []
    while o + 16 <= len(b):
        s, u, inc, _ = struct.unpack(e + "IIII", b[o:o+16]); o += 16 + inc; out.append(s + u / div)
    assert o == len(b), "truncated " + f
    return out
X = sys.argv[1]
rows = []
for f in sorted(glob.glob(X + "/pcaps_c_orig_T8/*.pcap")) + sorted(glob.glob(X + "/pcaps_c/*.pcap")):
    i = os.path.basename(f)[:-5]
    if "pcaps_c/" in f and "_T8_" in i: continue           # use the untouched originals for T8
    t = sorted(times(f)); pk = t
    gaps = [b - a for a, b in zip(t, t[1:])] or [0]
    m = re.match(r"[A-Z]+_(T\d)_n(\d+)", i)
    kind = m.group(1) if m else i[:7]
    rows.append((i, kind, len(t), t[0], t[-1] - t[0], max(gaps)))
print("captures checked:", len(rows))
by = {}
for r in rows: by.setdefault(r[1], []).append(r)
print("kind     n  max_gap_s(median / max)   duration_s(median / max)")
med = lambda v: sorted(v)[len(v) // 2]
for k in sorted(by):
    g = [r[5] for r in by[k]]; d = [r[4] for r in by[k]]
    print(f"{k:8}{len(g):3}  {med(g):7.1f} / {max(g):8.1f}      {med(d):8.1f} / {max(d):8.1f}")
lim = {"T3": 20, "T4": 20, "T5": 30, "T6": 45, "T7": 75, "T8": 20, "T9": 20}
bad = [r for r in rows if r[5] > lim.get(r[1], 20) or r[4] > 3600]
print("suspicious (gap above limit):", len(bad))
for r in bad: print("  ", r[0], "packets", r[2], "start", dt.datetime.fromtimestamp(r[3]).isoformat(" ", "seconds"), "duration %.0f maxgap %.0f" % (r[4], r[5]))
s = sorted(rows, key=lambda r: r[3])
print("first start", dt.datetime.fromtimestamp(s[0][3]), " last start", dt.datetime.fromtimestamp(s[-1][3]))
print("breaks > 10 min between captures:")
for a, b in zip(s, s[1:]):
    if b[3] - (a[3] + a[4]) > 600: print("  after", a[0], dt.datetime.fromtimestamp(a[3] + a[4]).strftime("%d %H:%M"), "-> before", b[0], dt.datetime.fromtimestamp(b[3]).strftime("%d %H:%M"))
