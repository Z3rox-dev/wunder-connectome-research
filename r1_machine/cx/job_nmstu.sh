#!/bin/bash
# Students WITHOUT mask weights (uniform rows) for the hidden-test-mask hypothesis (follow-up to RT60 if it wins on site).
# ./job_nmstu.sh A|B : A = PA recipe (teacher E8A) -> PANM_s96/s197; B = QB recipe (teacher LTA, sx) -> QBNM_s96/s197. 2 jobs on the GPU.
# Marker NMSTU_DONE / NMSTU_FAIL in logs/queue_lab.out. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
if [ "$1" = A ]; then T=E8A; X=""; N=PANM; else T=LTA; X="--sx 256,2048"; N=QBNM; fi
TP=/dev/shm/train_tch$T.npy; [ -f $TP ] || TP=data/train_tch$T.npy
[ -f data/valid_tch$T.npy ] || ln -sf /dev/shm/valid_tch$T.npy data/valid_tch$T.npy
S="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 $X --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --teacher $TP --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name ${N}_s96 $S --seed 96 > logs/${N}_s96.log 2>&1 &
sleep 60
python train.py --name ${N}_s197 $S --seed 197 > logs/${N}_s197.log 2>&1 &
wait
[ -s runs/${N}_s96_last.pt ] && [ -s runs/${N}_s197_last.pt ] && echo NMSTU_DONE >> logs/queue_lab.out || echo NMSTU_FAIL >> logs/queue_lab.out
