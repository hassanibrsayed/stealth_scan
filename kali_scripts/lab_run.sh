#!/bin/bash
# usage: ./lab_run.sh [REPS]     (run as user kali, NOT with sudo)
# optional: TIMINGS="4" ./lab_run.sh 1   (quick test)
TARGET=10.0.10.20; SSHP=2222; PW="${LAB_PW:?set LAB_PW to the sudo password of the lab VMs}"; REPS=${1:-5}; TIMINGS=${TIMINGS:-"1 2 3 4"}
OUT=$HOME/pcaps2; mkdir -p "$OUT"; LOG="$OUT/run.log"
SSHO="-o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=5"
rs()    { ssh -p $SSHP $SSHO kali@$TARGET "$@"; }
ksudo() { echo "$PW" | sudo -S -p '' "$@"; }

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
  echo "   $1: $n packets"; [ "$n" -lt 10 ] && echo "   [!] too few packets in $1"
}

normal_client() {
  local endt=$((SECONDS+$1))
  while [ $SECONDS -lt $endt ]; do
    case $((RANDOM%6)) in
      0) curl -s http://$TARGET/ -o /dev/null ;;
      1) curl -s http://$TARGET/f100k.bin -o /dev/null ;;
      2) curl -s http://$TARGET/f5m.bin -o /dev/null ;;
      3) ssh $SSHO kali@$TARGET "uptime; ls /etc | head -20" >/dev/null 2>&1 ;;
      4) ping -c $((1+RANDOM%4)) -q $TARGET >/dev/null ;;
      5) for k in 1 2 3; do curl -s http://$TARGET/f1k.bin -o /dev/null & done; wait ;;
    esac
    sleep "$(awk -v r=$RANDOM 'BEGIN{printf "%.2f", r/32768*3}')"
  done
}

reps_for()   { case $1 in 1) echo $((REPS/2));; 2) echo $((REPS*2));; *) echo $((REPS*4));; esac; }
rand_ports() { case $1 in 1) echo $((5+RANDOM%6));; 2) echo $((20+RANDOM%81));; *) echo $((20+RANDOM%981));; esac; }
declare -A SCANS=( [SYN]="-sS" [FIN]="-sF" [NULL]="-sN" [XMAS]="-sX" [DECOY]="-sS -D RND:5" )
declare -A NPORTS=( [1]=10 [2]=100 [3]=1000 [4]=1000 )

for name in "${!SCANS[@]}"; do
  for T in $TIMINGS; do
    for i in $(seq 1 "$(reps_for $T)"); do
      id="${name}_T${T}_$(printf %02d $i)"
      s=$(( RANDOM % 900 + 1 )); n=$(rand_ports $T); e=$(( s + n - 1 ))
      echo "[+] $id ports 22,80,$s-$e"
      start_cap "$id"
      ksudo nmap ${SCANS[$name]} -T$T -Pn -p 22,80,$s-$e -n --max-retries 1 $TARGET >>"$LOG" 2>&1
      stop_cap "$id"
    done
  done
done

for i in $(seq 1 $((REPS*8))); do
  id="NORMAL_$(printf %02d $i)"; echo "[+] $id"
  start_cap "$id"
  normal_client 60 & p1=$!
  normal_client 60 & p2=$!
  wait $p1 $p2
  stop_cap "$id"
done
echo "Done -> $OUT"
