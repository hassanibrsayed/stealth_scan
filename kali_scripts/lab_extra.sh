#!/bin/bash
# usage: ./lab_extra.sh [REPS]   (run as kali, only AFTER lab_run.sh finished)
TARGET=10.0.10.20; SSHP=2222; PW="${LAB_PW:?set LAB_PW to the sudo password of the lab VMs}"; REPS=${1:-10}
OUT=$HOME/pcaps2_extra; mkdir -p "$OUT"; LOG="$OUT/run.log"
pgrep -f lab_run.sh >/dev/null && { echo "lab_run.sh still running"; exit 1; }
SSHO="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5"
rs()    { ssh -p $SSHP $SSHO kali@$TARGET "$@"; }
ksudo() { echo "$PW" | sudo -S -p '' "$@"; }
start_cap() {
  rs "echo $PW | sudo -S -p '' sh -c 'nohup tcpdump -i eth0 -U -Z kali -w /tmp/$1.pcap not tcp port $SSHP >/dev/null 2>&1 </dev/null &'"; sleep 2; }
stop_cap() {
  sleep 2; rs "echo $PW | sudo -S -p '' pkill -INT -x tcpdump"; sleep 2
  scp -q -P $SSHP $SSHO kali@$TARGET:/tmp/$1.pcap "$OUT/$1.pcap"; rs "rm -f /tmp/$1.pcap"
  local n; n=$(tcpdump -nr "$OUT/$1.pcap" 2>/dev/null | wc -l)
  echo "   $1: $n packets"; [ "$n" -lt 10 ] && echo "   [!] too few packets in $1"; }
busy_client() {
  local endt=$((SECONDS+$1))
  while [ $SECONDS -lt $endt ]; do
    for k in $(seq 1 $((5+RANDOM%15))); do curl -s http://$TARGET/f100k.bin -o /dev/null & done
    ssh $SSHO kali@$TARGET "ls /etc >/dev/null" &
    nc -z -w1 $TARGET 80; nc -z -w1 $TARGET 22
    wait
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", r/32768}')"
  done; }

for T in 2 3 4; do
  for i in $(seq 1 $((REPS*2))); do
    id="CONNECT_T${T}_$(printf %02d $i)"
    s=$(( RANDOM % 900 + 1 )); n=$(( 20 + RANDOM % 981 )); [ $T = 2 ] && n=$(( 20 + RANDOM % 81 )); e=$(( s + n - 1 ))
    echo "[+] $id ports 22,80,$s-$e"
    start_cap "$id"
    ksudo nmap -sT -T$T -Pn -p 22,80,$s-$e -n --max-retries 1 $TARGET >>"$LOG" 2>&1
    stop_cap "$id"
  done
done
for i in $(seq 1 $((REPS*4))); do
  id="BUSY_$(printf %02d $i)"; echo "[+] $id"
  start_cap "$id"
  busy_client 60 & p1=$!; busy_client 60 & p2=$!; busy_client 60 & p3=$!
  wait $p1 $p2 $p3
  stop_cap "$id"
done
echo "Done -> $OUT"
