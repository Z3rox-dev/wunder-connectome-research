#!/bin/bash
# TCN label members trained on train + V2 x3 (LE8TCNV2 s96/197/300/400; tcn 256x11, 8 ep, --graph 1) for the recency-aware cross-fitted valid part of
# the B teacher (V1 targets from these, V2 targets from LE8TCN (train + V1 x3)). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for p in "96 197" "300 400"; do set -- $p
  ./queue_lab.sh LE8TCNV2 0 "--cell tcn --hid 256 --layers 11 --epochs 8 --addvalid v2 --vrep 3 --graph 1" $1 &
  sleep 60
  ./queue_lab.sh LE8TCNV2 0 "--cell tcn --hid 256 --layers 11 --epochs 8 --addvalid v2 --vrep 3 --graph 1" $2 &
  wait
done
echo TCNV2_DONE >> logs/queue_lab.out
