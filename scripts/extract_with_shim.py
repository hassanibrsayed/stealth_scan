#!/usr/bin/env python3
"""Run the frozen extract_windows.py with the stand-in reader. In memory only, TARGET is replaced and a source-address column is added.
usage: python3 extract_with_shim.py EXTRACT_WINDOWS.py PCAP_DIR TARGET_IP OUT.csv"""
import os, sys, shutil, tempfile
src_file, pcaps, target, out = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "shim"))
code = open(src_file).read(); line = "TARGET = '10.0.10.20'"
assert code.count(line) == 1
for a, b in (("'ports_per_pkt','label','timing','group']", "'ports_per_pkt','label','timing','group','src']"),
             ("label, timing, name])", "label, timing, name, src])")):      # only adds the source address column
    assert code.count(a) == 1
    code = code.replace(a, b)
home = tempfile.mkdtemp()
os.environ.update(HOME=home, PCAPS=os.path.abspath(pcaps), W="30"); os.environ.pop("MINPKT", None)
exec(compile(code.replace(line, "TARGET = %r" % target), src_file, "exec"), {"__name__": "__main__"})
shutil.move(os.path.join(home, "windows_W30.csv"), out)
