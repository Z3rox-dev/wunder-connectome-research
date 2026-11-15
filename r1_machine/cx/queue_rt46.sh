#!/bin/bash
# RT46 = RT45's B (QL_s96 + QLR_s96 + LX_s96) with RT44's A (PAL160 x2, LRU A teacher). Then LRU-student variants on the GPU (local, teacher LTLL):
# STLTLR128 (lru-N128 d192 L2) and STLTLRS (lru-N96 short init .5-.99), seed 96, vs STLTLR_s96 (r3 .4389). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
python make_csub8.py sub/RT46 --a runs/PAL160_s96_last.pt runs/PAL160_s197_last.pt --b runs/QL_s96_last.pt runs/QLR_s96_last.pt runs/LX_s96_last.pt > logs/rt46_build.log 2>&1 || echo RT46_FAIL >> logs/queue_lab.out
ref311/bin/python check_submission.py sub/RT46 40 > logs/check_RT46_40.log 2>&1
cp sub/RT46.zip /workspace/submission_RT46_LRU_A_LRUstudentB.zip && echo RT46_DONE >> logs/queue_lab.out || echo RT46_FAIL >> logs/queue_lab.out
SK="--addvalid v1 --vrep 3 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTLL.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 4 --graph 1 --sx 256,2048"
python train.py --name STLTLR128_s96 $SK --cell lru-N128 --seed 96 > logs/STLTLR128_s96.log 2>&1
python train.py --name STLTLRS_s96 $SK --cell lru-N96-a500-b9900 --seed 96 > logs/STLTLRS_s96.log 2>&1
python eval_mix.py STLTLR128_s96 STLTLRS_s96 > logs/lrusv_eval.log 2>&1
{ python plots/v2abs.py STLTLR128_s96 STLTLRS_s96 STLTLR_s96; python plots/v2ens.py STLTL_s96+STLTL_s197+STLTLR128_s96 STLTL_s96+STLTL_s197+STLTLRS_s96 STLTL_s96+STLTL_s197+STLTLR_s96; } > logs/lrusv.log 2>&1
echo LRUSV_DONE >> logs/queue_lab.out
