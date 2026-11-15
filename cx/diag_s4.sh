#!/bin/bash
# speed diagnosis on support-4 (torch 2.5.1): --fast 1 with/without pinned memory, train-only vs addvalid+RB. ~100 batches each, alone on the GPU.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
K="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --compile 1 --evals 1 --seed 300 --teacher data/train_tch12.npy --kdreg 0.5,0.5,0.5,2"
run() { name=$1; shift; env $1 python train.py --name DG_$name $K "${@:2}" > logs/DG_$name.log 2>&1; python3 - "$name" <<'PY'
import re, sys
n = sys.argv[1]; L = [l for l in open(f'logs/DG_{n}.log') if l.startswith('b ')]
d = {int(l.split()[1].split('/')[0]): float(re.search(r't (\d+)s', l).group(1)) for l in L}
ks = sorted(d); a, b = ks[2], ks[-1]
print(n, 'ms/batch', round((d[b] - d[a]) / (b - a) * 1000), 'batches', a, '->', b, flush=True)
PY
}
run A CX_NOPIN=0 --epochs 0.25 --fast 1
run B CX_NOPIN=1 --epochs 0.25 --fast 1
run C CX_NOPIN=0 --epochs 0.2 --fast 1 --addvalid v1 --vrep 3 --rblab data/train_rb5.npy --rba 0.5
run D CX_NOPIN=1 --epochs 0.2 --fast 1 --addvalid v1 --vrep 3 --rblab data/train_rb5.npy --rba 0.5
run E CX_NOPIN=0 --epochs 0.2 --fast 0 --addvalid v1 --vrep 3 --rblab data/train_rb5.npy --rba 0.5
echo DIAG_DONE >> logs/queue_lab.out
