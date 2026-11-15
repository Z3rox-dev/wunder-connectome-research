#!/bin/bash
# main: label-level inductive-bias screen, sequential (one compiled job at a time: disk). Waits for LTW. Never stops machines; never submits.
cd /workspace/cx
while kill -0 71240 2>/dev/null; do sleep 60; done
T="--teacher data/train_tch10.npy"
./queue_lab.sh LNZ 5100 "--innoise 0.1 $T" "96 197"
./queue_lab.sh LSX 5100 "--sx 256~2048 $T" "96 197"
./queue_lab.sh LNU 5100 "--unmix 0 $T" "96 197"
./queue_lab.sh LWIN 5100 "--win 1000 --burn 300 --wbs 64 $T" "96 197"
./queue_lab.sh LSSL 5100 "--ssl 0.3 $T" "96 197"
echo LABMAIN_DONE >> logs/queue_lab.out
