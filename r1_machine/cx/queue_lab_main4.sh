#!/bin/bash
# main: one-factor sweep of the LABEL-MEMBER recipe (100%, 8 ep, kd 0, V1x3; ref LE8F_s96 .6895 / s197 .6889). Sequential (disk). Never stops machines; never submits.
cd /workspace/cx
while pgrep -f "name LE8TCNT_s96" > /dev/null; do sleep 60; done
T="--teacher data/train_tch10.npy"
./queue_lab.sh LE8LR05 0 "--epochs 8 --lr 0.0005 $T" 96
./queue_lab.sh LE8LR2 0 "--epochs 8 --lr 0.002 $T" 96
./queue_lab.sh LE8BS32 0 "--epochs 8 --bs 32 $T" 96
echo LABMAIN4_DONE >> logs/queue_lab.out
