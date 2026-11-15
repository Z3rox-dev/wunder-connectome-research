#!/bin/bash
# HYPOTHESIS: a third model family (causal rotary transformer) adds teacher diversity on the large tick like the TCN did.
# Early-stopped transformer label member (kd 0, 100% + V1x3, 8 ep), after RT31 on main. Never stops machines; never submits.
cd /workspace/cx
until grep -q RT31_DONE logs/queue_lab.out 2>/dev/null; do sleep 60; done
./queue_lab.sh LE8TF 0 "--epochs 8 --cell tf-k512-s512-h8 --hid 256 --layers 6 --bs 32 --chunk 2000 --lr 0.0005 --teacher data/train_tch10.npy" 96
