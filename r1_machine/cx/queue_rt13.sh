#!/bin/bash
# RT13 = A BV3GF_T12H_s96/s197 + B LXGV1 x4: HP07 + wd .06 + valid repeated ONCE (vrep 1) = lowest-memorisation large set. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --sx 128,1024 --wd 0.06 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --unmix 1 --sside 48 --vrep 1"
for pair in "96 197" "300 400"; do
  set -- $pair; python train.py --name LXGV1_s$1 $B --seed $1 > logs/LXGV1_s$1.log 2>&1 &
  sleep 90; python train.py --name LXGV1_s$2 $B --seed $2 > logs/LXGV1_s$2.log 2>&1 &
  wait
done
until grep -q RT12_DONE logs/queue_build1112.out 2>/dev/null; do sleep 120; done
python make_csub6.py sub/RT13 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXGV1_s96_last.pt runs/LXGV1_s197_last.pt runs/LXGV1_s300_last.pt runs/LXGV1_s400_last.pt > logs/rt13_build.log 2>&1
ref311/bin/python check_submission.py sub/RT13 300 > logs/check_RT13_300.log 2>&1
cp sub/RT13.zip /workspace/submission_RT13_routed_A2gen2_B4hp07wd06vrep1.zip; echo RT13_DONE > logs/queue_rt13.out
