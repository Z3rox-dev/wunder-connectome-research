#!/bin/bash
# Main box (idle until RT4 build): VAkr25_s197 (weak small-tick KD .25, pairs with support-2 VAkr25_s96) + VAlxO_s96 (large set, large-tick train seqs oversampled x2, subset_fit_big2) vs VAlx_s96.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAkr25_s197 $K --kdreg 0.25,0.25,0.25,2 --seed 197 > logs/VAkr25_s197.log 2>&1 &
sleep 120; python train.py --name VAlxO_s96 $K --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --subset data/subset_fit_big2.npy --seed 96 > logs/VAlxO_s96.log 2>&1 &
wait
python eval_mix.py VAkr25_s197 VAlxO_s96 > logs/ov_eval.log 2>&1
python plots/regime4_v2.py VAkr_s197 VAkr25_s197 > logs/ov_regime.log 2>&1; python plots/regime4_v2.py VAlx_s96 VAlxO_s96 >> logs/ov_regime.log 2>&1
echo OV_DONE > logs/queue_ov.out
