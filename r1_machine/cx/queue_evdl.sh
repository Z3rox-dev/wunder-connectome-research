#!/bin/bash
# EVENT-DIFF FEATURE at LABEL level (main): LE8F recipe + --evd 1, seed 96 -> vs LE8F_s96 (.6895, r3 .4278, quiet .3242) and LE8LRU_s96 (quiet .3641).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1 CX_NOPIN=1
./queue_lab.sh LE8FE 0 "--epochs 8 --evd 1 --graph 1 --teacher data/train_tch10.npy" 96
python plots/lru_where.py LE8FE_s96 LE8F_s96 LE8LRU_s96 > logs/evdl.log 2>&1
echo EVDL_DONE >> logs/queue_lab.out
