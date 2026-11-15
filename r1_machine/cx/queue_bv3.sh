#!/bin/bash
# Main box (USER-APPROVED 2026-10-19 "ok fallo"): BV3 = 3 T12H students trained on train + valid with valid x3 (--addvalid all --vrep 3), seeds 96/197 here + 400 on support; then C-kernel package + official check (in-sample on valid: technical check only). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q F32_DONE logs/queue_f32.out 2>/dev/null; do sleep 60; done
H="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3_T12H_s96 $H --seed 96 > logs/BV3_T12H_s96.log 2>&1 &
sleep 120; python train.py --name BV3_T12H_s197 $H --seed 197 > logs/BV3_T12H_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV3S_DONE /workspace/cx/logs/queue_bv3s.out' 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV3_T12H_s400_last.pt runs/
python make_csub5.py sub/BV3_t12h3 sub/U19_t10x3 runs/BV3_T12H_s96_last.pt runs/BV3_T12H_s197_last.pt runs/BV3_T12H_s400_last.pt > logs/bv3_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3_t12h3 1873 > logs/check_BV3_full.log 2>&1
cp sub/BV3_t12h3.zip /workspace/submission_BV3_ckernel_hier_t12x3_trainvalid_v3.zip; echo BV3_DONE
