#!/bin/bash
# LABEL-LEVEL scale augmentation (wnn-lob "varnorm"/market idea; earlier test only on KD students = blind): LE8F recipe + --jit J (no graph: jit unsupported), seeds 96/197 vs LE8F same seeds on V2.
# Usage: job_lx.sh NAME WAITMARK "FLAGS"  (generic label-level regulariser test, no graph)
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
N=$1; W=$2; F=$3
until grep -qx "$W" logs/queue_lab.out; do sleep 30; done
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher ${TCH:-data/train_tch10.npy} --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 $F"
python train.py --name ${N}_s300 $L --seed 300 > logs/${N}_s300.log 2>&1 & sleep 60
python train.py --name ${N}_s400 $L --seed 400 > logs/${N}_s400.log 2>&1 & wait
for s in 300 400; do [ -f runs/${N}_s${s}_last.pt ] || { echo LX_FAIL_$N >> logs/queue_lab.out; exit 1; }; done
python eval_mix.py ${N}_s300 ${N}_s400 > /dev/null 2>&1
{ python plots/v2abs.py ${N}_s300 ${N}_s400 LE8F_s300 LE8F_s400; python plots/r3_cluster.py ${N}_s300 ${N}_s400 LE8F_s300 LE8F_s400; } > logs/lx_$N.log 2>&1
echo LX_DONE_$N >> logs/queue_lab.out
