#!/bin/bash
# LRU label members, ONE AT A TIME (two in parallel OOM in the FFT conv): LE8LRU s197, s300 (LE8F recipe, lru-N128 d256 L3, --graph 1 --compile 0).
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for s in 197 300; do ./queue_lab.sh LE8LRU 0 "--epochs 8 --cell lru-N128 --hid 256 --layers 3 --graph 1 --compile 0" $s; done
echo LRU2_DONE >> logs/queue_lab.out
