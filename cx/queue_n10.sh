#!/bin/bash
# 11-10 generic launcher: runs the commands listed in a queue file (one per line), keeping at most MAXJ train.py processes on this machine.
# usage: queue_n10.sh QUEUEFILE [MAXJ=3]   (lines can be appended while it runs; an empty/absent line set ends after 2 idle hours)
cd /workspace/cx; Q=$1; MAXJ=${2:-3}; n=0; idle=0
while [ $idle -lt 240 ]; do
  total=$(grep -c . "$Q" 2>/dev/null); total=${total:-0}
  if [ $n -lt $total ]; then
    run=$(ps -eo args | grep -c "[t]rain.py --name")
    if [ $run -lt $MAXJ ]; then
      n=$((n+1)); cmd=$(sed -n "${n}p" "$Q"); echo "$(date -u +%H:%M:%S) launch $n: $cmd" >> logs/queue_n10.log
      (setsid nohup bash -c "$cmd" > /dev/null 2>&1 < /dev/null &); idle=0; sleep 75; continue
    fi
  else idle=$((idle+1)); fi
  sleep 30
done
echo "$(date -u +%H:%M:%S) queue runner exits" >> logs/queue_n10.log
