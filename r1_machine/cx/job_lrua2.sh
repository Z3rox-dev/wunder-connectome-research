#!/bin/bash
# extra PRODUCTION LRU label members (support-3): LE8LRUA s500/s600 (LE8A recipe + lru, serial) for a possible heavier-LRU B teacher.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for s in 500 600; do ./queue_lab.sh LE8LRUA 0 "--epochs 8 --addvalid all --cell lru-N128 --hid 256 --layers 3 --graph 1 --compile 0 --teacher data/train_tchLTA.npy" $s; done
echo LRUA2_DONE >> logs/queue_lab.out
