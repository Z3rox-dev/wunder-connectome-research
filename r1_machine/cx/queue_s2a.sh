#!/bin/bash
# Support box 2 (57067954, RTX 4090): seed-197 replicas of the regime fine-tune specialists (main runs seed 96 in queue_fs.sh),
# then VAkr25_s96 = VAkr recipe with weaker small-tick KD (kdreg .25,.25,.25,2) vs VAkr_s96 (.5,.5,.5,2).
# Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 3 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.0002 --unmix 1 --sside 48 --hier 128 --seed 197"
python train.py --name FS0_s197 $H --init runs/VAkr_s197.pt --regime 0.125 > logs/FS0_s197.log 2>&1 &
sleep 60; python train.py --name FA_s197 $H --init runs/VAkr_s197.pt > logs/FA_s197.log 2>&1 &
wait
python train.py --name FS3_s197 $H --sx 256,2048 --init runs/VAlx_s197.pt --regime 0.657 > logs/FS3_s197.log 2>&1 &
sleep 60; python train.py --name FAx_s197 $H --sx 256,2048 --init runs/VAlx_s197.pt > logs/FAx_s197.log 2>&1 &
wait
python eval_mix.py FS0_s197 FA_s197 FS3_s197 FAx_s197 > logs/fs2_eval.log 2>&1
python plots/regime4_v2.py VAkr_s197 FS0_s197 FA_s197 > logs/fs2_regime.log 2>&1; python plots/regime4_v2.py VAlx_s197 FS3_s197 FAx_s197 >> logs/fs2_regime.log 2>&1
echo FS2_DONE > logs/queue_s2a.out
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAkr25_s96 $K --kdreg 0.25,0.25,0.25,2 --seed 96 > logs/VAkr25_s96.log 2>&1
python eval_mix.py VAkr25_s96 > logs/kr25_eval.log 2>&1; python plots/regime4_v2.py VAkr_s96 VAkr25_s96 > logs/kr25_regime.log 2>&1
echo S2A_DONE >> logs/queue_s2a.out
