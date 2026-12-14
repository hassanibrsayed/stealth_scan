# Software versions (Task 5)

Read on 2026-11-30, after data collection. The author confirmed on 2026-12-01 that the virtual machines were not updated
since collection.

| Component | Version | Source |
|---|---|---|
| Target OS | Kali GNU/Linux Rolling 2026.2, kernel 6.19.14+kali-amd64 | `/etc/os-release`, `uname -r` on the target (pasted by the author) |
| tcpdump / libpcap (target) | 4.99.6 / 1.10.6 | `tcpdump --version` on the target |
| OpenSSH (target) | 10.3p1 Debian-4, OpenSSL 3.6.2 | `ssh -V` on the target |
| Apache (target) | 2.4.68 (Debian) | `apache2 -v` on the target |
| Attacker OS | Kali Linux 2026.2 (from the VM name; not read inside the guest) | VirtualBox VM list |
| Nmap | 7.99 | batch C logs |
| VirtualBox | 7.2.14 r174565 | `VBoxManage --version` |
| VM settings (each) | 2 CPU, 4096 MB, adapter 1 internal network, adapter 2 NAT | `VBoxManage showvminfo` |
| Capture filter | `not tcp port <management SSH port 2222>`, interface eth0, `-U` | `kali_scripts/lab_matched.sh` |
| Analysis | Python 3.12.3, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0, scikit-learn 1.9.0, TensorFlow 2.21.0, XGBoost 3.4.1 | imports in the analysis environment (WSL, CPU) |

LightGBM is not installed; XGBoost is used as the fallback named in the revision tasks.

Note for the paper: the target is also a Kali Linux system. Section 5.1 calls it only "a target Linux host".
The VM settings show a NAT adapter besides the internal network; Section 5.1 mentions the internal network only.
