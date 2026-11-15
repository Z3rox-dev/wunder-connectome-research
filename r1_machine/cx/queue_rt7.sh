#!/bin/bash
# RT7 = A BV3GF_T12H_s96/s197 + B LXW x4: final large set = HP07 params WITHOUT sx, trained with RANDOM WINDOWS (win 1000 burn 300, 64/step) on all data
# (train + valid x3, teacher tch12R2). Proxy: HPW1k vs HP07 normal +.0011 large tick (4/5 seeds). LXW_s96/s197 here, s300/s400 on support-2 (queue_rt7s.sh).
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --wd 0.03 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --unmix 1 --sside 48 --win 1000 --burn 300 --wbs 64 --compile 1 --evals 4"
python train.py --name LXW_s96 $B --seed 96 > logs/LXW_s96.log 2>&1 &
sleep 90; python train.py --name LXW_s197 $B --seed 197 > logs/LXW_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 7774 root@142.115.153.129 'grep -q RT7S_DONE /workspace/cx/logs/queue_rt7s.out' < /dev/null 2>/dev/null; do sleep 120; done
for s in 300 400; do scp -q -P 7774 root@142.115.153.129:/workspace/cx/runs/LXW_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT7 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXW_s96_last.pt runs/LXW_s197_last.pt runs/LXW_s300_last.pt runs/LXW_s400_last.pt > logs/rt7_build.log 2>&1
ref311/bin/python check_submission.py sub/RT7 300 > logs/check_RT7_300.log 2>&1
cp sub/RT7.zip /workspace/submission_RT7_routed_A2gen2_B4hp07windows.zip; echo RT7_DONE > logs/queue_rt7.out
