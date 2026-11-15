#!/bin/bash
# Runs random-search trials with index % M == K (2 at a time), seed 300, LE8T recipe (train-only) + trial flags. Result per trial: last EVAL v1/v2 of the train log -> rs/results_K.tsv.
# Usage: rs/rs_run.sh K M. Never stops machines.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
K=$1; M=$2
BASE="--addvalid v1 --vrep 0 --layers 2 --chunk 1000 --teacher data/train_tch10.npy --kd 0 --unmix 1 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --compile 1 --evals 2 --nseq 0 --fast 1 --graph 1 --maskw data/train_pm.npy --seed 300"
mapfile -t LINES < ${CFG:-rs/configs.txt}; mine=()
for i in "${!LINES[@]}"; do [ $((i % M)) -eq $K ] && mine+=("${LINES[$i]}"); done
res() { local T=$1; local e=$(grep '^EVAL' logs/$T.log | tail -n 1); python - "$T" "$e" >> rs/results_${TAGR:-$K}.tsv <<'PY'
import sys, json
T, e = sys.argv[1], sys.argv[2]
try: d = json.loads(e[5:]); print(f"{T}\t{(d['v1'] * 936 + d['v2'] * 937) / 1873:.5f}\t{d['v1']:.5f}\t{d['v2']:.5f}")
except Exception as ex: print(f"{T}\tFAIL\t{ex}")
PY
}
for ((j=0; j<${#mine[@]}; j+=2)); do
  pids=(); tags=()
  for l in "${mine[j]}" "${mine[j+1]}"; do [ -z "$l" ] && continue; T=${l%%|*}; F=${l#*|}
    python train.py --name $T $BASE $F > logs/$T.log 2>&1 & pids+=($!); tags+=($T); sleep 45; done
  for p in "${pids[@]}"; do wait $p; done
  for T in "${tags[@]}"; do res $T; done
done
echo RS_DONE_${TAGR:-$K} >> logs/queue_lab.out
