#!/bin/bash
# A-SIDE LRU chain (support-3, local chain judge): teacher E8L = 6 LE8F + 3 LE8LRU (V1x3 members) -> kr students STE8L_s96/s197 (--graph 1)
# vs STE8 pair (.6922; E8 teacher). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py E8L LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 LE8LRU_s96 LE8LRU_s197 LE8LRU_s300 > logs/teacher_E8L.log 2>&1
grep -q DONE logs/teacher_E8L.log || { echo CHAINL_FAIL >> logs/queue_lab.out; exit 1; }
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8L.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
python train.py --name STE8L_s96 $SK --seed 96 > logs/STE8L_s96.log 2>&1 &
sleep 60
python train.py --name STE8L_s197 $SK --seed 197 > logs/STE8L_s197.log 2>&1 &
wait
python eval_mix.py STE8L_s96 STE8L_s197 STE8_s96 STE8_s197 > logs/chainl_eval.log 2>&1
{ python plots/v2abs.py STE8L_s96 STE8L_s197 STE8_s96 STE8_s197; python plots/v2ens.py STE8L_s96+STE8L_s197 STE8_s96+STE8_s197; } > logs/chainl.log 2>&1
echo CHAINL_DONE >> logs/queue_lab.out
