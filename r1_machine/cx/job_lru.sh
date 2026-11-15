#!/bin/bash
# HYPOTHESIS: an LRU label-member family adds large-tick teacher diversity like TCN did (E8 + 2 TCN: r3 +.0026 locally, confirmed on site by RT32).
# LE8LRU s96/s197: LE8F recipe (train + V1x3, kd 0, 8 ep) with --cell lru-N128 --hid 256 --layers 3 (LR5 student recipe). Judge on main: teacher-level
# V2 r3 of E8 (6 LE8F) + 2 LRU vs E8 + 2 LE8TCN. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
M=${1:---graph 1}
./queue_lab.sh LE8LRU 0 "--epochs 8 --cell lru-N128 --hid 256 --layers 3 $M" 96 &
sleep 60
./queue_lab.sh LE8LRU 0 "--epochs 8 --cell lru-N128 --hid 256 --layers 3 $M" 197 &
wait
echo LRU_DONE >> logs/queue_lab.out
