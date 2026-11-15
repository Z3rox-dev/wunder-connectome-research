#!/bin/bash
# final-candidate material: more seeds of RT32's QB students (teacher LTA, all valid, --graph 1): QB_s700, QB_s800. Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTA.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name QB_s700 $K --seed 700 > logs/QB_s700.log 2>&1 &
sleep 60
python train.py --name QB_s800 $K --seed 800 > logs/QB_s800.log 2>&1 &
wait
echo SEED2_QB_DONE >> logs/queue_lab.out
