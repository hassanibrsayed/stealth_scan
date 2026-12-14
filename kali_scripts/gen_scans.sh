#!/bin/bash
# usage: sudo ./gen_scans.sh [REPS]
TARGET=10.0.10.20; IFACE=eth0; REPS=${1:-5}
OUT=/home/kali/pcaps; mkdir -p "$OUT"; LOG="$OUT/nmap.log"

ping -c 2 -W 2 "$TARGET" >/dev/null || { echo "Target $TARGET unreachable. Aborting."; exit 1; }

declare -A SCANS=( [SYN]="-sS" [FIN]="-sF" [NULL]="-sN" [XMAS]="-sX" [DECOY]="-sS -D RND:5" )
declare -A NPORTS=( [1]=10 [2]=100 [3]=1000 [4]=1000 )

capture() {
  local f="$1"; shift
  tcpdump -i "$IFACE" -U -w "$f" host "$TARGET" >/dev/null 2>&1 &
  local pid=$!; sleep 1
  "$@" >>"$LOG" 2>&1
  sleep 1; kill $pid; wait $pid 2>/dev/null
  local n; n=$(tcpdump -nr "$f" 2>/dev/null | wc -l)
  [ "$n" -lt 10 ] && echo "   [!] only $n packets in $(basename $f)"
}

for name in "${!SCANS[@]}"; do
  for T in 1 2 3 4; do
    for i in $(seq 1 "$REPS"); do
      start=$(( (RANDOM % 900) + 1 )); end=$(( start + NPORTS[$T] - 1 ))
      f="$OUT/${name}_T${T}_$(printf %02d $i).pcap"
      echo "[+] $name T$T run $i  ports 22,80,$start-$end"
      capture "$f" nmap ${SCANS[$name]} -T$T -Pn -p 22,80,$start-$end -n --max-retries 1 "$TARGET"
    done
  done
done

for i in $(seq 1 $((REPS*4))); do
  f="$OUT/NORMAL_$(printf %02d $i).pcap"
  echo "[+] NORMAL run $i"
  capture "$f" bash -c "for k in 1 2 3 4 5; do curl -s http://$TARGET/ -o /dev/null; ping -c 2 -q $TARGET; echo | nc -w1 $TARGET 22; sleep 1; done"
done
echo "Done -> $OUT"
