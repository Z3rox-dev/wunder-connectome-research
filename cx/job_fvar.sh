#!/bin/bash
# F-step knob sweep, in-period judge (STETT -> V1 fine-tune -> V2), floor 0 base. Usage: job_fvar.sh NAME "EXTRA FLAGS" ; seeds 96/197. Writes FV_DONE_$NAME.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
N=$1; E=$2
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --sx 256,2048 --teacher /dev/shm/train_tchETT.npy"
for s in 96 197; do python train.py --name ${N}_s$s $H $E --init runs/STETT_s${s}_last.pt --seed 7 > logs/${N}_s$s.log 2>&1 || { echo FV_FAIL_$N >> logs/queue_lab.out; exit 1; }; done
python eval_mix.py ${N}_s96 ${N}_s197 > /dev/null 2>&1; python plots/v2abs.py FF0_s96 FF0_s197 ${N}_s96 ${N}_s197 > logs/fv_$N.log 2>&1
echo FV_DONE_$N >> logs/queue_lab.out
