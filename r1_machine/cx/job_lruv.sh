#!/bin/bash
# LRU label-member variants (support-2, serial, after LRU2): N256 (bigger complex state), d320, 4 layers; seed 96 vs LE8LRU_s96 (V2 .6892, r3 .4362).
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
until grep -qx LRU2_DONE logs/queue_lab.out; do sleep 30; done
./queue_lab.sh LE8LRUN256 0 "--epochs 8 --cell lru-N256 --hid 256 --layers 3 --graph 1 --compile 0" 96
./queue_lab.sh LE8LRUD320 0 "--epochs 8 --cell lru-N128 --hid 320 --layers 3 --graph 1 --compile 0" 96
./queue_lab.sh LE8LRUL4 0 "--epochs 8 --cell lru-N128 --hid 256 --layers 4 --graph 1 --compile 0" 96
echo LRUV_DONE >> logs/queue_lab.out
