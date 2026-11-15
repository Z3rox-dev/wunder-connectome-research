#!/bin/bash
# TCN label members train + V2 x3 (LE8TCNV2 s300/s400) on main (s3 does s96/s197): cross-fitted valid part of the B teacher (RT52). Writes TCNV2M_DONE / TCNV2M_FAIL.
export CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for s in 300 400; do ./queue_lab.sh LE8TCNV2 0 "--cell tcn --hid 256 --layers 11 --epochs 8 --addvalid v2 --vrep 3 --graph 1 --teacher data/train_tch10.npy" $s & sleep 60; done; wait
[ -f runs/LE8TCNV2_s300.pt ] && [ -f runs/LE8TCNV2_s400.pt ] && echo TCNV2M_DONE >> logs/queue_lab.out || echo TCNV2M_FAIL >> logs/queue_lab.out
