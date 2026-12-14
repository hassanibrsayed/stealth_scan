#!/bin/bash
# BATCH C (confirmation data): FAST and SLOW/EVASIVE scans with the SAME port-count levels, random order.
# usage (as kali, NOT sudo):  ./lab_matched.sh plan      -> only print the job list and estimated time
#                             ./lab_matched.sh test      -> 2 short captures into ~/pcaps_c_test
#                             ./lab_matched.sh           -> full run into ~/pcaps_c (resumable: finished captures are skipped)
TARGET=10.0.10.20; SSHP=2222; PW="${LAB_PW:?set LAB_PW to the sudo password of the lab VMs}"; REPS=2; SIZES="3 5 10 16"   # total ports per scan, including 22 and 80
MODE=${1:-run}; OUT=$HOME/pcaps_c; [ "$MODE" = test ] && OUT=$HOME/pcaps_c_test
SSHO="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5"
rs()    { ssh -p $SSHP $SSHO kali@$TARGET "$@"; }
ksudo() { echo "$PW" | sudo -S -p '' "$@"; }

declare -A SC=( [SYN]="-sS" [FIN]="-sF" [NULL]="-sN" [XMAS]="-sX" [DECOY]="-sS -D RND:5" [CONNECT]="-sT" )
declare -A OPT=( [T3]="-T3" [T4]="-T4" [T5]="-T3 --scan-delay 2s" [T6]="-T3 --scan-delay 10s" [T7]="-T3 --scan-delay 20s" [T8]="-T3 -f" [T9]="-T3 --data-length 40 --ttl 37" )
declare -A DLY=( [T3]=0 [T4]=0 [T5]=2 [T6]=10 [T7]=20 [T8]=0 [T9]=0 )

jobs_list() {
  for r in $(seq 1 $REPS); do
    for n in $SIZES; do
      for name in SYN FIN NULL XMAS; do for t in T3 T4 T5 T6 T7 T8 T9; do echo "$name $t $n $r"; done; done
      for name in DECOY CONNECT; do for t in T3 T4; do echo "$name $t $n $r"; done; done
    done
  done
  for i in $(seq 1 10); do echo "BUSY H 0 $i"; echo "BUSY R 0 $i"; done
}
# fixed pseudo-random order, so that conditions are spread over the whole session
ordered() { jobs_list | awk 'BEGIN{srand(20261129)} {printf "%.12f %s\n", rand(), $0}' | sort -n | cut -d' ' -f2-; }

if [ "$MODE" = plan ]; then
  jobs_list | awk '{c[$1]++; if ($1=="BUSY") s+=65; else { d=($2=="T5")?2:($2=="T6")?10:($2=="T7")?20:0; s+=d*$3+9 }} END {for (k in c) print k, c[k]; printf "captures: %d, estimated time: %.1f hours (more if retries)\n", NR, s/3600}'
  exit 0
fi
mkdir -p "$OUT"; LOG="$OUT/run.log"
pgrep -f "lab_run.sh|lab_extra.sh|lab_hard" >/dev/null && { echo "another lab script is running"; exit 1; }
exec 9>/tmp/lab_matched.lock; flock -n 9 || { echo "lab_matched.sh is already running"; exit 1; }
ping -c 2 -W 2 $TARGET >/dev/null || { echo "target unreachable"; exit 1; }
rs hostname >/dev/null || { echo "ssh key not set up (port $SSHP)"; exit 1; }
rs "echo $PW | sudo -S -p '' pkill -INT -x tcpdump" >/dev/null 2>&1   # leftover from an interrupted run

start_cap() {
  rs "echo $PW | sudo -S -p '' sh -c 'rm -f /tmp/$1.pcap; nohup tcpdump -i eth0 -U -Z kali -w /tmp/$1.pcap not tcp port $SSHP >/dev/null 2>&1 </dev/null &'"
  sleep 2
}
stop_cap() {   # copy to a .part file first: an existing .pcap always means a finished capture
  sleep 2; rs "echo $PW | sudo -S -p '' pkill -INT -x tcpdump"; sleep 2
  scp -q -P $SSHP $SSHO kali@$TARGET:/tmp/$1.pcap "$OUT/$1.part" && mv "$OUT/$1.part" "$OUT/$1.pcap"; rs "rm -f /tmp/$1.pcap"
  local c; c=$(tcpdump -nr "$OUT/$1.pcap" 2>/dev/null | wc -l)
  echo "   $1: $c packets"; [ "$c" -lt 2 ] && echo "   [!] fewer than 2 packets in $1"
}
probe() { timeout 1 bash -c "echo > /dev/tcp/$TARGET/$1" >/dev/null 2>&1; }
monitor_client() { local endt=$((SECONDS+$1)); while [ $SECONDS -lt $endt ]; do probe 80; probe 22
    [ $((RANDOM%4)) -eq 0 ] && probe $((8000+RANDOM%100)); sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", 0.5+r/32768*2}')"; done; }
reconnect_client() { local endt=$((SECONDS+$1)); while [ $SECONDS -lt $endt ]; do curl -s -m 2 http://$TARGET/f1k.bin -o /dev/null
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", r/32768*0.6}')"; done; }
sweep_client() { local endt=$((SECONDS+$1)); while [ $SECONDS -lt $endt ]; do ping -c 3 -q $TARGET >/dev/null
    for p in 443 3306 8080 5432; do [ $((RANDOM%3)) -eq 0 ] && probe $p; done
    curl -s -m 2 http://$TARGET/ -o /dev/null; sleep $((2+RANDOM%5)); done; }
refused_client() {  # benign but only refused connections: a misconfigured application retrying closed ports
  local endt=$((SECONDS+$1)) ports=($((3000+RANDOM%500)) $((6000+RANDOM%500)))
  while [ $SECONDS -lt $endt ]; do probe ${ports[$((RANDOM%2))]}; sleep $((3+RANDOM%8)); done; }

run_job() {  # name timing nports rep
  local name=$1 t=$2 n=$3 r=$4 id s e plist
  if [ "$name" = BUSY ]; then
    id="BUSY_C${t}$(printf %02d $r)"; [ -f "$OUT/$id.pcap" ] && return
    echo "[+] $id"; start_cap "$id"
    if [ "$t" = H ]; then monitor_client 60 & p1=$!; reconnect_client 60 & p2=$!; sweep_client 60 & p3=$!; wait $p1 $p2 $p3
    else refused_client 60; fi
    stop_cap "$id"; return
  fi
  id="${name}_${t}_n$(printf %02d $n)r$r"; [ -f "$OUT/$id.pcap" ] && return
  s=$(( RANDOM % 800 + 100 )); e=$(( s + n - 3 ))            # 100..914: never overlaps 22, 80 or 2222
  plist="22,80,$s"; [ $n -gt 3 ] && plist="22,80,$s-$e"
  echo "[+] $id opts[${SC[$name]} ${OPT[$t]}] ports $plist"
  start_cap "$id"
  ksudo nmap ${SC[$name]} ${OPT[$t]} -Pn -p $plist -n --max-retries 1 $TARGET >>"$LOG" 2>&1
  stop_cap "$id"
}

if [ "$MODE" = test ]; then run_job SYN T3 3 1; run_job BUSY R 0 1; echo "Test done -> $OUT"; exit 0; fi
total=$(ordered | wc -l); i=0
while read -r a b c d; do i=$((i+1)); echo "== job $i/$total"; run_job $a $b $c $d </dev/null; done < <(ordered)
echo "Done -> $OUT ($(ls "$OUT"/*.pcap | wc -l) captures)"
