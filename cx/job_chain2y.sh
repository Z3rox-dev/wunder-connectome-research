#!/bin/bash
# local CHAIN test (support-2): teacher E8RY = 6 RBFY (RB on train sequences only, raw labels on V1) -> kr students STE8Y_s96/s197 (V1x3, 14 ep, --graph 1)
# vs STE8_s96/s197 (E8 teacher = 6 LE8F, same recipe; pair .6922) on V2. Predicts the A-side effect of RT37. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py E8RY RBFY_s96 RBFY_s197 RBFY_s300 RBFY_s400 RBFY_s500 RBFY_s600 > logs/teacher_E8RY.log 2>&1
grep -q DONE logs/teacher_E8RY.log || { echo CHAINY_FAIL >> logs/queue_lab.out; exit 1; }
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STE8Y_s96 $SK --seed 96 > logs/STE8Y_s96.log 2>&1 &
sleep 60
python train.py --name STE8Y_s197 $SK --seed 197 > logs/STE8Y_s197.log 2>&1 &
wait
python eval_mix.py STE8Y_s96 STE8Y_s197 STE8_s96 STE8_s197 RBFY_s96 RBFY_s197 RBFY_s300 RBFY_s400 RBFY_s500 RBFY_s600 > logs/chainy_eval.log 2>&1
{ python plots/v2abs.py STE8Y_s96 STE8Y_s197 STE8R_s96 STE8R_s197 STE8_s96 STE8_s197; python plots/v2ens.py STE8Y_s96+STE8Y_s197 STE8R_s96+STE8R_s197 STE8_s96+STE8_s197 RBFY_s96+RBFY_s197+RBFY_s300+RBFY_s400+RBFY_s500+RBFY_s600 RBF05_s96+RBF05_s197+RBF05_s300+RBF05_s400+RBF05_s500+RBF05_s600; } > logs/chainy_rb.log 2>&1
echo CHAINY_DONE >> logs/queue_lab.out
