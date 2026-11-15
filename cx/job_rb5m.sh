#!/bin/bash
# RB vs control, paired seeds 900/1000 on main with the FAST recipe (--fast 1 --chunk 2000 for BOTH arms; the chunk factor cancels in the pairing).
# train_rb5 lives in /dev/shm (main disk full). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1
[ -s /dev/shm/train_rb5.npy ] || python rb_predict.py 5 5 RB5_f0 RB5_f1 > logs/rb_predict5.log 2>&1
grep -q DONE logs/rb_predict5.log || { echo RB5M_FAIL >> logs/queue_lab.out; exit 1; }
for s in 900 1000; do
  ./queue_lab.sh LE8TF2 0 "--epochs 8 --vrep 0 --fast 1 --chunk 2000 --teacher data/train_tch10.npy" $s &
  sleep 60
  ./queue_lab.sh RBT05F2 0 "--epochs 8 --vrep 0 --fast 1 --chunk 2000 --rblab data/train_rb5.npy --rba 0.5 --teacher data/train_tch10.npy" $s &
  wait
done
echo RB5M_DONE >> logs/queue_lab.out
