#!/bin/bash
# RT9 = A BV3GF_T12H_s96/s197 + B LXL x4: PERIOD-ROBUST large set = HP03 recipe (sx 512,4096, lr 7e-4, kd 20, hier 96, normal training) on all data; better on holdout in every sub-market + V2 c0/c2 (worse only on the misleading V2 c1).
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --kd 20 --sx 512,4096 --wd 0.01 --hier 96 --mse 0.05 --dist 1.0 --lr 0.0007 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --unmix 1 --sside 48 --compile 1 --evals 4"
python train.py --name LXL_s96 $B --seed 96 > logs/LXL_s96.log 2>&1 &
sleep 90; python train.py --name LXL_s197 $B --seed 197 > logs/LXL_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 7774 root@142.115.153.129 'grep -q RT9S_DONE /workspace/cx/logs/queue_rt9s.out' < /dev/null 2>/dev/null; do sleep 120; done
for s in 300 400; do scp -q -P 7774 root@142.115.153.129:/workspace/cx/runs/LXL_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT9 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXL_s96_last.pt runs/LXL_s197_last.pt runs/LXL_s300_last.pt runs/LXL_s400_last.pt > logs/rt9_build.log 2>&1
ref311/bin/python check_submission.py sub/RT9 300 > logs/check_RT9_300.log 2>&1
cp sub/RT9.zip /workspace/submission_RT9_routed_A2gen2_B4longmemory4096.zip; echo RT9_DONE > logs/queue_rt9.out
