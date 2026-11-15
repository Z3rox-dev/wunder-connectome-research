#!/bin/bash
# Generic label-member screen = LE8T recipe (train-only, addvalid v1 vrep 0, 8 ep) + extra flags. Judge: nm_compare vs LE8T same seeds (pool s300..s1000).
# Usage: job_x.sh TAG "EXTRA FLAGS" SEED... (seeds run 2 at a time); GRAPH env (default 1). Marker X_<TAG>_DONE / X_<TAG>_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
T=$1; X=$2; shift 2
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph ${GRAPH:-1} --maskw data/train_pm.npy $X"
S=("$@"); runs=""
for ((i=0; i<${#S[@]}; i+=2)); do
  for s in ${S[i]} ${S[i+1]}; do python train.py --name LE8${T}_s$s $L --seed $s > logs/LE8${T}_s$s.log 2>&1 & sleep 60; done; wait
done
for s in "${S[@]}"; do [ -f runs/LE8${T}_s${s}_last.pt ] || { echo X_${T}_FAIL >> logs/queue_lab.out; exit 1; }; runs="$runs LE8${T}_s$s"; done
python eval_mix.py $runs > logs/eval_LE8$T.log 2>&1
echo X_${T}_DONE >> logs/queue_lab.out
