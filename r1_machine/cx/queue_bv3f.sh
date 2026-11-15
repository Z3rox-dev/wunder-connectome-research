#!/bin/bash
# Main box (site probe #2 of the user-approved recency plan, built ahead; submission needs user OK): BV3F = the 3 BV3 models fine-tuned on ALL valid sequences only (true mask, teacher12 KD), 3 epochs, max lr 2e-4. Then package + official check (in-sample, technical only) after the BV3 check finishes. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3F_T12H_s96 $H --init runs/BV3_T12H_s96_last.pt --seed 96 > logs/BV3F_T12H_s96.log 2>&1 &
sleep 60; python train.py --name BV3F_T12H_s197 $H --init runs/BV3_T12H_s197_last.pt --seed 197 > logs/BV3F_T12H_s197.log 2>&1 &
wait
python train.py --name BV3F_T12H_s400 $H --init runs/BV3_T12H_s400_last.pt --seed 400 > logs/BV3F_T12H_s400.log 2>&1
until grep -q BV3_DONE logs/queue_bv3.out 2>/dev/null; do sleep 60; done
python make_csub5.py sub/BV3F_t12h3 sub/U19_t10x3 runs/BV3F_T12H_s96_last.pt runs/BV3F_T12H_s197_last.pt runs/BV3F_T12H_s400_last.pt > logs/bv3f_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3F_t12h3 1873 > logs/check_BV3F_full.log 2>&1
cp sub/BV3F_t12h3.zip /workspace/submission_BV3F_ckernel_hier_t12x3_validfinetune.zip; echo BV3F_DONE
