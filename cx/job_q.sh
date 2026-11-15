#!/bin/bash
# "Prossimo cambio di quota" decisive test at LABEL level (LE8T recipe, train-only, 8 ep), graph OFF for both arms (aux heads unsupported in graph mode).
# Usage: job_q.sh SEED... ; per seed runs QAUX (--aux4 .3 --occ .3) and QCTL (no aux) on the same box, 2 jobs at a time. Markers in logs/queue_q.out.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
L="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile ${COMPILE:-1} --evals 4 --nseq 0 --fast 1 --graph 0 --maskw data/train_pm.npy"
while ! grep -qx AUX4_DONE logs/queue_q.out 2>/dev/null; do grep -qx AUX4_FAIL logs/queue_q.out 2>/dev/null && exit 1; sleep 60; done
for s in "$@"; do
  python train.py --name QAUX_s$s $L --aux4 0.3 --occ 0.3 --seed $s > logs/QAUX_s$s.log 2>&1 & sleep 60
  python train.py --name QCTL_s$s $L --seed $s > logs/QCTL_s$s.log 2>&1 &
  wait
  for r in QAUX_s$s QCTL_s$s; do [ -f runs/${r}_last.pt ] || { echo Q_FAIL_$r >> logs/queue_q.out; exit 1; }; done
  echo Q_SEED_${s}_DONE >> logs/queue_q.out
done
echo Q_ALL_DONE >> logs/queue_q.out
