#!/bin/bash
# CUDA-graph training check on a support box: label recipe (train-only), ~150 batches each, alone on the GPU.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
K="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --compile 1 --evals 1 --seed 300 --teacher data/train_tch12.npy --kdreg 0.5,0.5,0.5,2 --epochs 0.3"
run() { name=$1; shift; env $1 python train.py --name DG_$name $K "${@:2}" > logs/DG_$name.log 2>&1; python3 - "$name" <<'PY'
import re, sys, json
n = sys.argv[1]; L = [l for l in open(f'logs/DG_{n}.log') if l.startswith('b ')]
d = {int(l.split()[1].split('/')[0]): float(re.search(r't (\d+)s', l).group(1)) for l in L}
ks = sorted(d); a, b = ks[2], ks[-1]; ev = [json.loads(l[5:]) for l in open(f'logs/DG_{n}.log') if l.startswith('EVAL')]
print(n, 'ms/batch', round((d[b] - d[a]) / (b - a) * 1000), 'batches', a, '->', b, '| v1 %.4f v2 %.4f' % (ev[-1]['v1'], ev[-1]['v2']) if ev else 'NO EVAL', flush=True)
PY
}
run F CX_NOPIN=1 --fast 1
run G CX_NOPIN=1 --graph 1
run H CX_NOPIN=0 --graph 1
run I CX_NOPIN=1 --graph 1 --rblab data/train_rb5.npy --rba 0.5 --addvalid v1 --vrep 3
echo DIAGG_DONE >> logs/queue_lab.out
