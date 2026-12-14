# Stealth port-scan detection: testbed data, code and results

Code, window-level feature files, frozen protocols and result files for the manuscript
*"What Does a Cross-Condition Test Measure? Packet-Volume Confounds, Rule Baselines and
Frozen Confirmation in Stealth Port-Scan Detection"* (under review).

All scan traffic is real Nmap traffic generated in an isolated VirtualBox testbed
(attacker 10.0.10.100, target 10.0.10.20, internal network only).

## Layout

| Path | Content |
|---|---|
| `kali_scripts/` | Collection scripts run on the lab VMs (`lab_*.sh`, `gen_scans.sh`), IP defragmentation (`defrag_t8.py`) and window feature extraction (`extract_windows.py`, `extract_features.py`) |
| `scripts/` | Training and evaluation: `train.py` (capture-grouped CV, ablation, cross-condition test), `tune.py`, `rules.py` (rule baseline), `perm_imp.py`, `learning_curve.py`, `make_sf.py` (volume-normalised features), `eval_batchC.py`, `eval_external.py`, figures |
| `scripts/shim/scapy/` | Minimal standard-library packet reader used in place of Scapy for the external check (reproduces the batch C feature rows exactly) |
| `scripts/posthoc/` | Post-hoc analyses (XGBoost, capture level, bootstrap intervals, Nadeau-Bengio test, W = 120 s, results without the DECOY class, discarded windows) |
| `data/` | Window-level feature files, W = 30 s (`main`, `extra`, `hard`, `hard_b`, `batch_c`) and W = 120 s |
| `results/` | Per-window predictions, summaries and logs behind the tables of the paper and Additional file 1 |
| `figures/` | Figures 1-6 of the paper |
| `PROTOCOL_batchC.md`, `PROTOCOL_external.md` | Frozen protocols with their recorded SHA-256 hashes (`*.sha256`) |

## Requirements

Python 3.12 on Linux (CPU). See `requirements.txt` (versions used: scikit-learn 1.9.0,
TensorFlow 2.21.0, XGBoost 3.4.1, NumPy 2.5.1, pandas 3.0.5, SciPy 1.18.0).
Collection: Kali Linux 2026.2, Nmap 7.99, tcpdump 4.99.6.

## Reproducing the main results

```bash
cd data
python3 ../scripts/train.py main_W30.csv extra_W30.csv hard_W30.csv hard_b_W30.csv --out res_v3.csv
python3 ../scripts/tune.py  main_W30.csv extra_W30.csv hard_W30.csv hard_b_W30.csv --out res_tuned_v3.csv
python3 ../scripts/eval_batchC.py batch_c_W30.csv      # confirmation batch C (frozen protocol)
```

Add `--quick` to any of these for a short smoke test. Some scripts contain absolute paths of the original analysis machine; adjust them to your checkout.

## Verifying the frozen protocols

```bash
sha256sum -c PROTOCOL_batchC.sha256
sha256sum -c PROTOCOL_external.sha256
```

Expected differences:
- `kali_scripts/lab_matched.sh` does not match its recorded hash, because the lab password was
  removed before publication. The collection scripts now read it from the environment variable
  `LAB_PW`; nothing else was changed.
- The three external capture files (`../external_probing/*.pcapng`) are third-party data and are
  not included (see below).

## Packet captures

The raw packet captures (about 5 GB) are not stored in this repository. They will be deposited
on Zenodo; the DOI will be added here.

## Third-party data

The external check uses probing captures from another laboratory (reference [51] of the paper).
These captures, the features derived from them and the per-window predictions on them are not
redistributed here; only aggregated results (`results/res_ext_summary.csv`,
`results/revision/external_summary.csv`) are included. Obtain the captures from their original source.

## Licence

Code: MIT licence (`LICENSE`). Data, results and figures: CC BY 4.0.
