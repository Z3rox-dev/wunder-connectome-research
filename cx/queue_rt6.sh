#!/bin/bash
# FINAL-RECIPE large set with HP07 params (+.0014 r3 on 3 proxy seeds) and the large-tick gen-2 teacher tch12R2 (as RT2; HP07+LG not additive in proxy): LXH s96/s197 here,
# s300/s400 on support-2 (queue_rt5s.sh); then build RT5 = A BV3GF_T12H_s96/s197 + B LXH x4 (NOT submitted). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --sx 128,1024 --wd 0.03 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --unmix 1 --sside 48"
python train.py --name LXH2_s96 $B --seed 96 > logs/LXH2_s96.log 2>&1 &
sleep 90; python train.py --name LXH2_s197 $B --seed 197 > logs/LXH2_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 7774 root@142.115.153.129 'grep -q RT6S_DONE /workspace/cx/logs/queue_rt6s.out' < /dev/null 2>/dev/null; do sleep 300; done
for s in 300 400; do scp -q -P 7774 root@142.115.153.129:/workspace/cx/runs/LXH2_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT6 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXH2_s96_last.pt runs/LXH2_s197_last.pt runs/LXH2_s300_last.pt runs/LXH2_s400_last.pt > logs/rt6_build.log 2>&1
ref311/bin/python check_submission.py sub/RT6 300 > logs/check_RT6_300.log 2>&1
cp sub/RT6.zip /workspace/submission_RT6_routed_A2gen2_B4hp07.zip; echo RT6_DONE > logs/queue_rt6.out
