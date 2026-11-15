#!/bin/bash
# main: early-stopping point per tick group. Label members (100%, kd 0, V1x3) at 6/10/12 epochs vs 8 (LE8F_s96 r0/r1/r2 .8183/.7775/.7337, r3 .4278). Never stops machines; never submits.
cd /workspace/cx
T="--teacher data/train_tch10.npy"
./queue_lab.sh LE10F 0 "--epochs 10 $T" 96
./queue_lab.sh LE12F 0 "--epochs 12 $T" 96
./queue_lab.sh LE6F 0 "--epochs 6 $T" 96
python plots/v2abs.py LE6F_s96 LE8F_s96 LE10F_s96 LE12F_s96 > logs/epoch_scan.log 2>&1
echo LABMAIN5_DONE >> logs/queue_lab.out
