#!/bin/bash
# main: label-level mask-weight floor screen (50%, 5 ep; base LE5 .6862/.6848 with maskfloor .1). Sequential. Never stops machines; never submits.
cd /workspace/cx
T="--teacher data/train_tch10.npy"
./queue_lab.sh LE5MF1 5100 "--epochs 5 --maskfloor 1.0 $T" "96 197"
./queue_lab.sh LE5MF3 5100 "--epochs 5 --maskfloor 0.3 $T" "96 197"
./queue_lab.sh LE5MF0 5100 "--epochs 5 --maskfloor 0.02 $T" "96 197"
echo LABMAIN3_DONE >> logs/queue_lab.out
