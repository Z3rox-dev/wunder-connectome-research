#!/bin/bash
# Main box (2-job policy). SENC_s500 (5th seed, pair UT10_s500) + MG12s_d256L3 (big shared-encoder model, first member of a possible SENC teacher); after SENC_s500: MG12s_d256L3_s2 (second seed). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
running() { ps -o args -C python | grep -q "train.py --name $1 "; }
python train.py --name SENC_s500 --cell mingru-H192 --layers 2 --hid 192 $B --seed 500 --senc 128 > logs/SENC_s500.log 2>&1 &
sleep 120; python train.py --name MG12s_d256L3 --cell mingru-H256 --layers 3 --hid 256 $B --seed 203 --senc 128 > logs/MG12s_d256L3.log 2>&1 &
while running SENC_s500; do sleep 120; done
python eval_mix.py SENC_s500 UT10_s500 > logs/senc5_eval.log 2>&1; python paired_boot.py UT10_s500 SENC_s500 > logs/senc5_boot.log 2>&1; echo SENC5_DONE
python train.py --name MG12s_d256L3_s2 --cell mingru-H256 --layers 3 --hid 256 $B --seed 204 --senc 128 > logs/MG12s_d256L3_s2.log 2>&1 &
wait
python eval_mix.py MG12s_d256L3 MG12s_d256L3_s2 MG11u_d256L3 UT10_s96 > logs/mg12s_eval.log 2>&1; echo MG12S_DONE
