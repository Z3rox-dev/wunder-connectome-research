#!/bin/bash
# Main box (after LXG_s96/s197): REGIME FINE-TUNE SPECIALISTS (proxy, train + V1 x3, judge V2 per regime).
# FS0 = VAkr_s96 fine-tuned 3 ep lr 2e-4 on tick .125 only (train + V1 of that regime); FA = same on all regimes (control).
# FS3 = VAlx_s96 fine-tuned on large tick only; FAx = control. Exchange rate: +.01 corr in tick .125 = +.0031 global (largest).
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "DONE best" logs/LXG_s96.log 2>/dev/null && grep -q "DONE best" logs/LXG_s197.log 2>/dev/null; do sleep 60; done
H="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 3 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.0002 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name FS0_s96 $H --init runs/VAkr_s96.pt --regime 0.125 > logs/FS0_s96.log 2>&1 &
sleep 60; python train.py --name FA_s96 $H --init runs/VAkr_s96.pt > logs/FA_s96.log 2>&1 &
wait
python train.py --name FS3_s96 $H --sx 256,2048 --init runs/VAlx_s96.pt --regime 0.657 > logs/FS3_s96.log 2>&1 &
sleep 60; python train.py --name FAx_s96 $H --sx 256,2048 --init runs/VAlx_s96.pt > logs/FAx_s96.log 2>&1 &
wait
python eval_mix.py FS0_s96 FA_s96 FS3_s96 FAx_s96 > logs/fs_eval.log 2>&1
python plots/regime4_v2.py VAkr_s96 FS0_s96 FA_s96 > logs/fs_regime.log 2>&1; python plots/regime4_v2.py VAlx_s96 FS3_s96 FAx_s96 >> logs/fs_regime.log 2>&1
echo FS_DONE > logs/queue_fs.out
