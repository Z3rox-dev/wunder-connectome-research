#!/bin/bash
# Wide B-side students (B rows are cheap on site, 10-29). ./job_wb.sh A|B S1 S2 [W=256] : A = PAW (E8A), B = QBW (LTA, sx).
# Marker WB_DONE / WB_FAIL in logs/queue_lab.out. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
W=${4:-256}
if [ "$1" = A ]; then T=E8A; X=""; N=PA$W; elif [ "$1" = C ]; then T=12R2; X="--sx 256,2048"; N=LX$W; else T=LTA; X="--sx 256,2048"; N=QB$W; fi
TP=/dev/shm/train_tch$T.npy; [ -f $TP ] || TP=data/train_tch$T.npy
S="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 $X --cell mingru-H$W --layers 2 --hid $W --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher $TP --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name ${N}_s$2 $S --seed $2 > logs/${N}_s$2.log 2>&1 &
sleep 60
python train.py --name ${N}_s$3 $S --seed $3 > logs/${N}_s$3.log 2>&1 &
wait
[ -s runs/${N}_s$2_last.pt ] && [ -s runs/${N}_s$3_last.pt ] && echo WB_DONE >> logs/queue_lab.out || echo WB_FAIL >> logs/queue_lab.out
