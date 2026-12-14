# Batch C: confirmation protocol (written 2026-11-29, before batch C was collected)

## Question
In batches A and B, timing/evasion condition and packets per window changed together. Batch C asks:
do the count-based models also fail on FAST scans (T3, T4) when they probe only a few ports?

A slow scan cannot be given a high-volume 30 s window, so matching port counts does NOT equalise packets per window.
Batch C therefore adds the missing cell (fast timing, low volume) and uses the same port-count levels for every condition.

## Data (kali_scripts/lab_matched.sh)
- Total ports per scan: 3, 5, 10, 16 (22 and 80 included). 2 repetitions. Fixed pseudo-random order.
- SYN, FIN, NULL, XMAS at T3, T4, T5, T6, T7, T8, T9 (224 captures); DECOY and CONNECT at T3, T4 (32).
- Benign: 10 mixed sessions as in BUSY_H, and 10 "refused only" sessions (new: only refused connections).
- 276 captures. Same hosts and tools as before, so this is NOT an external validation.

## Frozen before collection (scripts/eval_batchC.py; hashes in PROTOCOL_batchC.sha256)
- Training data: the four earlier CSVs only. Test data: batch C only.
- Features: 19 count-based, and the 14 scale-free features exactly as defined earlier.
- Rules: exactly the rules and thresholds of rules.py.
- Models with the earlier default settings, 3 seeds. No tuning on batch C.
- Training regimes: (a) T3+T4 scans + all earlier benign and connect-scan windows (DECOY included for T3/T4),
  (b) all earlier data.
- Windows with fewer than 2 packets are discarded, as before. Report how many captures give no window.

## Primary comparisons and what would count against our current explanation
H1 (volume): T3+T4-trained count-based models have clearly lower recall on T3/T4 captures with 3-5 ports than on the
    high-volume T3/T4 data they were trained on. If they do NOT fail on these, packet volume alone does not explain
    the earlier slow-scan failure.
H2 (scale-free): on batch C, trained on T3+T4, scale-free features give higher macro-F1 than count-based features.
H3 (rules): report rules against every learned model. No direction is assumed.
Also report: false positives on benign_mixed and benign_refused separately. The rules are EXPECTED to be weak on
refused-only traffic (it looks like a small connect() sweep); this is part of the test, and rules must not be changed.

## After seeing the data
Report all of the above whatever the outcome. Any change to features, rules or settings is a new post-hoc analysis
and must be labelled as such.
