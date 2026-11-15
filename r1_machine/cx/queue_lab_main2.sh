#!/bin/bash
# main: label-level screen part 2 (after LNZ): tw+fut, tw at 100%, then remaining probes. Sequential (disk). Never stops machines; never submits.
cd /workspace/cx
while kill -0 73637 2>/dev/null; do sleep 60; done
T="--teacher data/train_tch10.npy"
./queue_lab.sh LTWF 5100 "--tw 0.3 --twp 0.5 --fut 0.5 $T" "96 197"
./queue_lab.sh LTW0 0 "--tw 0.3 --twp 0.5 $T" "96 197"
./queue_lab.sh LWIN 5100 "--win 1000 --burn 300 --wbs 64 $T" "96 197"
./queue_lab.sh LSX 5100 "--sx 256~2048 $T" "96 197"
./queue_lab.sh LNU 5100 "--unmix 0 $T" "96 197"
echo LABMAIN2_DONE >> logs/queue_lab.out
