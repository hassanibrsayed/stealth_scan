#!/usr/bin/env python3
"""Re-extract window features with the unchanged extraction logic (stand-in reader), for any window length.
In memory only: TARGET, source-address and window-index columns, and a log of discarded (<2 packet) windows.
usage: python3 extract_w.py EXTRACT_WINDOWS.py PCAP_DIR TARGET_IP W OUT.csv   (also writes OUT_dropped.csv)"""
import os, sys, shutil, tempfile
import pandas as pd
src_file, pcaps, target, W, out = sys.argv[1:6]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "shim"))
code = open(src_file).read()
dropped = []
for a, b in (("TARGET = '10.0.10.20'", "TARGET = %r" % target),
             ("'ports_per_pkt','label','timing','group']", "'ports_per_pkt','label','timing','group','src','w']"),
             ("label, timing, name])", "label, timing, name, src, w])"),
             ("if n < MINPKT: continue", "if n < MINPKT: DROPPED.append((name, label, timing, src, w, n)); continue")):
    assert code.count(a) == 1, a
    code = code.replace(a, b)
home = tempfile.mkdtemp()
os.environ.update(HOME=home, PCAPS=os.path.abspath(pcaps), W=str(W)); os.environ.pop("MINPKT", None)
exec(compile(code, src_file, "exec"), {"__name__": "__main__", "DROPPED": dropped})
shutil.move(os.path.join(home, "windows_W%d.csv" % int(W)), out)
pd.DataFrame(dropped, columns=["group", "label", "timing", "src", "w", "n_pkts"]).to_csv(out[:-4] + "_dropped.csv", index=False)
