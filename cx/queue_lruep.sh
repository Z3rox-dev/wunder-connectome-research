#!/bin/bash
# LRU label members: epoch optimum (minGRU's 8 ep may not apply to a linear recurrence): LE12LRU (12 ep) and LE5LRU (5 ep) seed 96 vs LE8LRU_s96 (.6892, r3 .4362).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1 CX_NOPIN=1
./queue_lab.sh LE12LRU 0 "--epochs 12 --cell lru-N128 --hid 256 --layers 3 --graph 1 --compile 0 --teacher data/train_tch10.npy" 96
./queue_lab.sh LE5LRU 0 "--epochs 5 --cell lru-N128 --hid 256 --layers 3 --graph 1 --compile 0 --teacher data/train_tch10.npy" 96
{ python plots/v2abs.py LE12LRU_s96 LE5LRU_s96 LE8LRU_s96; } > logs/lruep.log 2>&1
echo LRUEP_DONE >> logs/queue_lab.out
