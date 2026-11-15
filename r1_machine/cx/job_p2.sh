#!/bin/bash
# s2: PATH feature test with same-box controls (LE8T recipe, graph 1). Usage: job_p2.sh SEED...  Markers in logs/queue_lab.out.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1 --maskw data/train_pm.npy"
for s in "$@"; do
  CX_PATH=1 python train.py --name LE8PATH_s$s $L --seed $s > logs/LE8PATH_s$s.log 2>&1 & sleep 60
  python train.py --name LE8PCTL_s$s $L --seed $s > logs/LE8PCTL_s$s.log 2>&1 &
  wait
  for r in LE8PATH_s$s LE8PCTL_s$s; do [ -f runs/${r}_last.pt ] || { echo P2_FAIL_$r >> logs/queue_lab.out; exit 1; }; done
  echo P2_SEED_${s}_DONE >> logs/queue_lab.out
done
echo P2_ALL_DONE >> logs/queue_lab.out
