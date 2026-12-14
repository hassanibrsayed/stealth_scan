#!/bin/bash
# BATCH B of the hard conditions: repetitions 6-10 (+ BUSY_H11-20) into ~/pcaps2_hard_b. usage: ./lab_hard2.sh (run as kali, NOT sudo), ~2.5 h
# T5 = slow scan delay 2s | T6 = delay 10s | T7 = delay 20s | T8 = fragments (-f) | T9 = data-length+ttl
TARGET=10.0.10.20; SSHP=2222; PW="${LAB_PW:?set LAB_PW to the sudo password of the lab VMs}"; REPS=${1:-5}
OUT=$HOME/pcaps2_hard_b; mkdir -p "$OUT"; LOG="$OUT/run.log"
SSHO="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5"
rs()    { ssh -p $SSHP $SSHO kali@$TARGET "$@"; }
ksudo() { echo "$PW" | sudo -S -p '' "$@"; }

pgrep -f "lab_run.sh|lab_extra.sh" >/dev/null && { echo "another lab script is running"; exit 1; }
ping -c 2 -W 2 $TARGET >/dev/null || { echo "target unreachable"; exit 1; }
rs hostname >/dev/null || { echo "ssh key not set up (port $SSHP)"; exit 1; }

start_cap() {
  rs "echo $PW | sudo -S -p '' sh -c 'nohup tcpdump -i eth0 -U -Z kali -w /tmp/$1.pcap not tcp port $SSHP >/dev/null 2>&1 </dev/null &'"
  sleep 2
}
stop_cap() {
  sleep 2; rs "echo $PW | sudo -S -p '' pkill -INT -x tcpdump"; sleep 2
  scp -q -P $SSHP $SSHO kali@$TARGET:/tmp/$1.pcap "$OUT/$1.pcap"; rs "rm -f /tmp/$1.pcap"
  local n; n=$(tcpdump -nr "$OUT/$1.pcap" 2>/dev/null | wc -l)
  echo "   $1: $n packets"; [ "$n" -lt 4 ] && echo "   [!] too few packets in $1"
}
probe() { timeout 1 bash -c "echo > /dev/tcp/$TARGET/$1" >/dev/null 2>&1; }

# benign clients that look a bit like scanning
monitor_client() {   # health checker: same few ports, repeated, plus occasional closed ports
  local endt=$((SECONDS+$1))
  while [ $SECONDS -lt $endt ]; do
    probe 80; probe 22
    [ $((RANDOM%4)) -eq 0 ] && probe $((8000+RANDOM%100))
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", 0.5+r/32768*2}')"
  done
}
reconnect_client() { # many short connections to port 80
  local endt=$((SECONDS+$1))
  while [ $SECONDS -lt $endt ]; do
    curl -s -m 2 http://$TARGET/f1k.bin -o /dev/null
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", r/32768*0.6}')"
  done
}
sweep_client() {     # ping bursts + a handful of misconfigured-app connections to closed ports
  local endt=$((SECONDS+$1))
  while [ $SECONDS -lt $endt ]; do
    ping -c 3 -q $TARGET >/dev/null
    for p in 443 3306 8080 5432; do [ $((RANDOM%3)) -eq 0 ] && probe $p; done
    curl -s -m 2 http://$TARGET/ -o /dev/null
    sleep $((2+RANDOM%5))
  done
}

declare -A SC=( [SYN]="-sS" [FIN]="-sF" [NULL]="-sN" [XMAS]="-sX" )

# ---- slow scans ----
run_scan() {  # id nmap-options nports
  local id=$1 opts=$2 n=$3 s e
  s=$(( RANDOM % 900 + 1 )); e=$(( s + n - 1 ))
  echo "[+] $id opts[$opts] ports 22,80,$s-$e"
  start_cap "$id"
  ksudo nmap $opts -Pn -p 22,80,$s-$e -n --max-retries 1 $TARGET >>"$LOG" 2>&1
  stop_cap "$id"
}
for name in SYN FIN NULL XMAS; do
  for i in $(seq 6 10); do
    run_scan "${name}_T5_$(printf %02d $i)" "${SC[$name]} -T3 --scan-delay 2s"  16
    run_scan "${name}_T6_$(printf %02d $i)" "${SC[$name]} -T3 --scan-delay 10s" 8
    run_scan "${name}_T7_$(printf %02d $i)" "${SC[$name]} -T3 --scan-delay 20s" 5
  done
done
# ---- evasive variants ----
for name in SYN FIN NULL XMAS; do
  for i in $(seq 6 10); do
    run_scan "${name}_T8_$(printf %02d $i)" "${SC[$name]} -T3 -f" $((50+RANDOM%200))
    run_scan "${name}_T9_$(printf %02d $i)" "${SC[$name]} -T3 --data-length 40 --ttl 37" $((50+RANDOM%200))
  done
done
# ---- hard benign (label BUSY, merged into NORMAL in train.py) ----
for i in $(seq 11 20); do
  id="BUSY_H$(printf %02d $i)"; echo "[+] $id"
  start_cap "$id"
  monitor_client 60 & p1=$!
  reconnect_client 60 & p2=$!
  sweep_client 60 & p3=$!
  wait $p1 $p2 $p3
  stop_cap "$id"
done
echo "Done -> $OUT"
