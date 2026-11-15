#!/bin/bash
# Main box, 2-job policy. Pairs HSKIP_s197 with GMOM_s96 (stage 4 of queue_lit4), then SENC+HSKIP combination on seeds 96/197. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
running() { ps -o args -C python | grep -q "train.py --name $1 "; }
while running SENC_s197 || running KDYc2_s96; do sleep 60; done
sleep 400      # let queue_lit4 run its kdy3 eval and start GMOM_s96 first
python train.py --name HSKIP_s197 $B --seed 197 --hskip 1 > logs/HSKIP_s197.log 2>&1
python eval_mix.py HSKIP_s197 UT10_s197 > logs/hsk2_eval.log 2>&1; python paired_boot.py UT10_s197 HSKIP_s197 > logs/hsk2_boot.log 2>&1; echo HSK2_DONE
while running GMOM_s96; do sleep 60; done
python train.py --name SH_s96 $B --seed 96 --senc 128 --hskip 1 > logs/SH_s96.log 2>&1 &
sleep 120; python train.py --name SH_s197 $B --seed 197 --senc 128 --hskip 1 > logs/SH_s197.log 2>&1 &
wait
python eval_mix.py SH_s96 SH_s197 SENC_s96 SENC_s197 HSKIP_s96 HSKIP_s197 UT10_s96 UT10_s197 > logs/sh_eval.log 2>&1
python paired_boot.py UT10_s96 SH_s96 SENC_s96 HSKIP_s96 > logs/sh_boot1.log 2>&1; python paired_boot.py UT10_s197 SH_s197 SENC_s197 HSKIP_s197 > logs/sh_boot2.log 2>&1; echo SH_DONE
