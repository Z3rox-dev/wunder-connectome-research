#!/bin/bash
# Main box (site probe, user-approved recency series): BV3FL = BV3 models fine-tuned on ALL valid with LABELS ONLY (--vkd 0: no KD from the train-only teacher), 3 ep, lr 2e-4 -> direct site test of the "teacher dilutes recency" hypothesis vs BV3F (.66566). Quick technical check on 300 valid seqs (same kernel/arch as BV3F). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--validonly all --vkd 0 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 96 197 400; do python train.py --name BV3FL_T12H_s$s $H --init runs/BV3_T12H_s${s}_last.pt --seed $s > logs/BV3FL_T12H_s$s.log 2>&1; done
python make_csub5.py sub/BV3FL_t12h3 sub/U19_t10x3 runs/BV3FL_T12H_s96_last.pt runs/BV3FL_T12H_s197_last.pt runs/BV3FL_T12H_s400_last.pt > logs/bv3fl_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3FL_t12h3 300 > logs/check_BV3FL_300.log 2>&1
cp sub/BV3FL_t12h3.zip /workspace/submission_BV3FL_ckernel_hier_t12x3_validfinetune_labels.zip; echo BV3FL_DONE
