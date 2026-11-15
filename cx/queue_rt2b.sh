#!/bin/bash
# Main box: RT2b = exact RT2 recipe with NEW SEEDS (site noise calibration). Set A (BV3GF recipe: fit + valid x3, gen-2 targets G, kd30, + 3-ep KD fine-tune): seeds 500/600 here. Set B (LX recipe: all train + valid x3, R2, kdreg, sx 256,2048, no FT): seeds 500/600 on support, 700/800 here after A. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchG.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3G_T12H_s500 $A --seed 500 > logs/BV3G_T12H_s500.log 2>&1 &
sleep 120; python train.py --name BV3G_T12H_s600 $A --seed 600 > logs/BV3G_T12H_s600.log 2>&1 &
wait
F="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tchG.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 500 600; do python train.py --name BV3GF_T12H_s$s $F --init runs/BV3G_T12H_s${s}_last.pt --seed $s > logs/BV3GF_T12H_s$s.log 2>&1; done
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name LX_s700 $B --seed 700 > logs/LX_s700.log 2>&1 &
sleep 120; python train.py --name LX_s800 $B --seed 800 > logs/LX_s800.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LXB_DONE /workspace/cx/logs/queue_lxb.out' < /dev/null 2>/dev/null; do sleep 300; done
for s in 500 600; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/LX_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT2b --a runs/BV3GF_T12H_s500_last.pt runs/BV3GF_T12H_s600_last.pt --b runs/LX_s500_last.pt runs/LX_s600_last.pt runs/LX_s700_last.pt runs/LX_s800_last.pt > logs/rt2b_build.log 2>&1
ref311/bin/python check_submission.py sub/RT2b 300 > logs/check_RT2b_300.log 2>&1
cp sub/RT2b.zip /workspace/submission_RT2b_routed_newseeds_noisecalibration.zip; echo RT2B_DONE
