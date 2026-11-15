#!/bin/bash
# PRODUCTION TCN label members with Rao-Blackwellised targets (support-4): LE8TCNA recipe (tcn 256x11, kd 0, 8 ep, train + ALL valid x3)
# + --rblab train_rb5 (valid_rb5 auto) --rba .5 + --graph 1 -> LE8TCNRA s96/s197/s300/s400 for the B-side (large-tick) RB teacher. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for p in "96 197" "300 400"; do set -- $p
  ./queue_lab.sh LE8TCNRA 0 "--cell tcn --hid 256 --layers 11 --epochs 8 --addvalid all --rblab data/train_rb5.npy --rba 0.5 --graph 1" $1 &
  sleep 60
  ./queue_lab.sh LE8TCNRA 0 "--cell tcn --hid 256 --layers 11 --epochs 8 --addvalid all --rblab data/train_rb5.npy --rba 0.5 --graph 1" $2 &
  wait
done
echo TCNR_DONE >> logs/queue_lab.out
