#!/bin/bash
# PRODUCTION LRU label members (speculative, pending the s2 confirmation): LE8A recipe (kd 0, 8 ep, train + ALL valid x3) with lru-N128 d256 L3,
# --graph 1 --compile 0, one at a time (FFT memory): LE8LRUA s96/s197/s300/s400 -> future B teacher = LTA members + LRU. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1
for s in 96 197 300 400; do ./queue_lab.sh LE8LRUA 0 "--epochs 8 --addvalid all --cell lru-N128 --hid 256 --layers 3 --graph 1 --compile 0 --teacher data/train_tch10.npy" $s; done
echo LRUA_DONE >> logs/queue_lab.out
