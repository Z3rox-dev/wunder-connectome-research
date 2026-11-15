#!/bin/bash
# S6 label members ONE AT A TIME (two concurrent S6 jobs run out of GPU memory at evaluation). Usage: job_s6seq.sh NAME CELL seed [seed ...]
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
N=$1; C=$2; shift 2
L="--addvalid ${AV:-v1} --vrep ${VREP:-3} --cell $C --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs ${EP:-8} --maskw data/train_pm.npy --teacher ${TCH:-data/train_tch10.npy} --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1"
for s in "$@"; do python train.py --name ${N}_s$s $L --seed $s > logs/${N}_s$s.log 2>&1 || { echo LX_FAIL_$N >> logs/queue_lab.out; exit 1; }; done
echo LX_DONE_$N >> logs/queue_lab.out
