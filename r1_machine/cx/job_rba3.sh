#!/bin/bash
# rba sweep at the 4-member level (main, train-only, --graph 1 --chunk 2000 = FV2/LE8TF2 recipe): rba .3, seeds 900-1200 vs RBT05F2 (rba .5) and LE8TF2 controls
# (caches on main). train_rb5 rebuilt into /dev/shm and deleted at the end (main shm is tight). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1
ln -sf /dev/shm/train_rb5.npy data/train_rb5.npy
[ -s /dev/shm/train_rb5.npy ] || python rb_predict.py 5 5 RB5_f0 RB5_f1 > logs/rb_predict5.log 2>&1
for p in "900 1000" "1100 1200"; do set -- $p
  ./queue_lab.sh RBT03G 0 "--epochs 8 --vrep 0 --graph 1 --chunk 2000 --rblab data/train_rb5.npy --rba 0.3 --teacher data/train_tch10.npy" $1 &
  sleep 45
  ./queue_lab.sh RBT03G 0 "--epochs 8 --vrep 0 --graph 1 --chunk 2000 --rblab data/train_rb5.npy --rba 0.3 --teacher data/train_tch10.npy" $2 &
  wait
done
python plots/v2ens.py LE8TF2_s900+LE8TF2_s1000+LE8TF2_s1100+LE8TF2_s1200 RBT05F2_s900+RBT05F2_s1000+RBT05F2_s1100+RBT05F2_s1200 RBT03G_s900+RBT03G_s1000+RBT03G_s1100+RBT03G_s1200 > logs/rba3_ens.log 2>&1
rm -f /dev/shm/train_rb5.npy data/train_rb5.npy /dev/shm/q_RBT03G_s*.npz
echo RBA3_DONE >> logs/queue_lab.out
