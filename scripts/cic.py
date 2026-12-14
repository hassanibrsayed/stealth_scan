import pandas as pd, glob, collections
base="/mnt/c/MUC materials/Al Alamin University/cyber forensics/digital forencies"
for f in sorted(glob.glob(base+"/reserch papers/archive (7)/*.csv"))+glob.glob(base+"/stealth_scan_experiments/stealth_scan_experiments/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv/*.csv"):
    hdr=pd.read_csv(f,nrows=0).columns.tolist()
    lab=[c for c in hdr if c.strip().lower()=="label"][0]
    cnt=collections.Counter()
    for ch in pd.read_csv(f,usecols=[lab],chunksize=500000,dtype=str): cnt.update(ch[lab].value_counts().to_dict())
    print(f.split('/')[-1],'| cols',len(hdr),'| src_ip',any(c.strip().lower() in('src ip','source ip') for c in hdr),'|',dict(cnt),flush=True)
