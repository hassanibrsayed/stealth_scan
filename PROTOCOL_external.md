# External transfer check on the Probing Dataset: protocol (written 2026-11-30, before the capture files were parsed)

## Data
Bertoli et al., Probing Dataset v1.0.0, doi:10.5281/zenodo.3558350; files old/pcap/{nmap,unicornscan,hping3}.pcapng from the
GitHub repository (git blob SHA-1 equal to the repository tree). At the time of writing only their size, first four bytes and
hashes had been read; no packet had been parsed.
Labels and addresses come ONLY from the table in old/README.md: target 192.168.181.1 (described as a Windows host VM);
one source address per tool and scan type. The table does not say which file holds which address; all three files are
processed and labels are assigned by source address.

| class | nmap | unicornscan | hping3 |
|---|---|---|---|
| SYN | .140 | .150 | .160 |
| CONNECT | .142 | .152 | - |
| NULL | .143 | .153 | .162 |
| XMAS | .144 | .154 | .163 |
| FIN | .145 | .156 | .164 |

TCP scan types outside our classes (reported, not scored for class): ACK .146 .157 .165, Window .147, Maimon .148,
"full XMAS" .155. UDP rows (.141 .151 .161) give no window because only TCP packets are used.
Other source addresses are unlabelled: report their number and predictions; they are NOT a false-positive measurement.

Stated in advance: "hping3 -Y" is listed as NULL, but in hping3 that option sets a reserved TCP flag bit, so these packets
may not be flag-less on the wire. The documented label is kept, and results are also shown without that source.

## Processing (frozen)
- Features: the unchanged extract_windows.py (30 s windows counted from the first TCP packet of each file, at least 2
  packets), run through extract_with_shim.py, which in memory only replaces the TARGET line, adds a source-address column
  (needed for the labels; Counter output of the script is then by file name) and supplies a standard-library reader instead of scapy. Check done before freezing: on the 276 batch C captures it reproduces batch_c_W30.csv exactly
  (538 windows, maximum absolute difference 0). That check covers classic pcap; the pcapng block reader is checked after
  freezing by comparing the packet count of each file with a second, independent count.
- Methods: the rules and models of eval_batchC.py (its code is imported, not copied), feature sets count19 and scalefree14,
  default settings, seeds 0-2. Training data: (a) "T3+T4" and (b) "all_earlier" from the four earlier files, as for
  batch C, and (c) "all_own" = (b) plus batch C. Nothing is trained, tuned or chosen on external data.

## Measures
Per class and tool, over windows: number of windows; share given the correct class; share flagged as any scan
(prediction not NORMAL). Out-of-vocabulary scan types: share flagged only. Seeds are averaged. No macro-F1 and no
false-positive rate are computed, because there is no labelled benign traffic.

## Interpretation, fixed in advance
This is a descriptive check of transfer to another lab, other tools and another target system. The number of windows is
expected to be very small, so it cannot establish detection rates or rank methods. No direction is predicted.
All results are reported whatever they are. Any later change is post hoc and must be labelled.
