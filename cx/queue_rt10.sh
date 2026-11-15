#!/bin/bash
# RT10 = A BV3GF_T12H_s96/s197 + B LXG x4: LOW-MEMORISATION large set = HP07 params with wd 0.06 (proxy HN3: smallest V1-seen/V2-unseen gap .042, holdout .4976),
# normal training on all data (train + valid x3, tch12R2). All 4 seeds here (2 at a time) after the running HPLL proxies. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q HP3X_DONE logs/queue_hp3x.out 2>/dev/null; do sleep 60; done
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --sx 128,1024 --wd 0.06 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --unmix 1 --sside 48"
for pair in "96 197" "300 400"; do
  set -- $pair; python train.py --name LXG_s$1 $B --seed $1 > logs/LXG_s$1.log 2>&1 &
  sleep 90; python train.py --name LXG_s$2 $B --seed $2 > logs/LXG_s$2.log 2>&1 &
  wait
done
python make_csub6.py sub/RT10 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXG_s96_last.pt runs/LXG_s197_last.pt runs/LXG_s300_last.pt runs/LXG_s400_last.pt > logs/rt10_build.log 2>&1
ref311/bin/python check_submission.py sub/RT10 300 > logs/check_RT10_300.log 2>&1
cp sub/RT10.zip /workspace/submission_RT10_routed_A2gen2_B4hp07wd06lowmemorization.zip; echo RT10_DONE > logs/queue_rt10.out
