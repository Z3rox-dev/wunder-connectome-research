#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1
PY=/venv/main/bin/python

echo "=== STEP 1: Build 20-Model Symmetric G6_OOF Super-Teacher ==="
$PY build_tchg6_oof.py

COMMON="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1"

echo "=== STEP 2: Run 11 Clean Production F-Steps with G6_OOF ==="
$PY train.py --name PARF_G6_TK15E_s96  $COMMON --teacher /dev/shm/train_tchG6A_oof.npy --tick 3 --nb 15 --init runs/PATK15E_s96_last.pt  --seed 96  > logs/PARF_G6_TK15E_s96.log 2>&1
$PY train.py --name PARF_G6_TK25_s197  $COMMON --teacher /dev/shm/train_tchG6A_oof.npy --tick 1 --nb 25 --init runs/PATK25_s197_last.pt  --seed 197 > logs/PARF_G6_TK25_s197.log 2>&1
$PY train.py --name PARF_G6_TK40E_s197 $COMMON --teacher /dev/shm/train_tchG6A_oof.npy --tick 5 --nb 40 --init runs/PATK40E_s197_last.pt --seed 197 > logs/PARF_G6_TK40E_s197.log 2>&1
$PY train.py --name PARF_G6_TK40E_s300 $COMMON --teacher /dev/shm/train_tchG6A_oof.npy --tick 5 --nb 40 --init runs/PATK40E_s300_last.pt --seed 300 > logs/PARF_G6_TK40E_s300.log 2>&1

$PY train.py --name QBRF_G6_TK40E_s96  $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --tick 5 --nb 40 --init runs/QBTK40E_s96_last.pt  --seed 96  > logs/QBRF_G6_TK40E_s96.log 2>&1
$PY train.py --name QBRF_G6_TK40E_s197 $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --tick 5 --nb 40 --init runs/QBTK40E_s197_last.pt --seed 197 > logs/QBRF_G6_TK40E_s197.log 2>&1
$PY train.py --name QBRF_G6_TK40E_s300 $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --tick 5 --nb 40 --init runs/QBTK40E_s300_last.pt --seed 300 > logs/QBRF_G6_TK40E_s300.log 2>&1
$PY train.py --name QBRF_G6_TK25_s197  $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --tick 1 --nb 25 --init runs/QBTK25_s197_last.pt  --seed 197 > logs/QBRF_G6_TK25_s197.log 2>&1
$PY train.py --name QBRF_G6_TK25_s300  $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --tick 1 --nb 25 --init runs/QBTK25_s300_last.pt  --seed 300 > logs/QBRF_G6_TK25_s300.log 2>&1
$PY train.py --name QBRF_G6_TK15E_s96  $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --tick 3 --nb 15 --init runs/QBTK15E_s96_last.pt  --seed 96  > logs/QBRF_G6_TK15E_s96.log 2>&1
$PY train.py --name LXRF_G6_s96        $COMMON --teacher /dev/shm/train_tchG6B_oof.npy --sx 256,2048 --nb 15          --init runs/LX_s96_last.pt       --seed 96  > logs/LXRF_G6_s96.log 2>&1

echo "=== STEP 3: Evaluate G6 vs G5 on Full Valid (1,873 seqs) ==="
$PY -c "
import os, sys, numpy as np
os.environ['CX_FASTSCAN'] = '1'
sys.path.insert(0, '/workspace/cx')
from build_tchg5_oof import predict_subset, report_split, VX, VR
all_idx = np.arange(len(VX))
def comb(pa, pb):
    out = pa.copy(); out[VR == 3] = pb[VR == 3]; return out
def make_2a_regw(p0, p1, w=(0.55, 0.30, 0.55)):
    out = 0.5 * (p0 + p1)
    for r in range(3): out[VR == r] = w[r] * p0[VR == r] + (1.0 - w[r]) * p1[VR == r]
    return out

P = {}
for g in ['G5', 'G6']:
    for k in ['PARF_'+g+'_TK15E_s96', 'PARF_'+g+'_TK25_s197', 'PARF_'+g+'_TK40E_s197',
              'QBRF_'+g+'_TK40E_s96', 'QBRF_'+g+'_TK40E_s197', 'QBRF_'+g+'_TK40E_s300',
              'QBRF_'+g+'_TK25_s197', 'QBRF_'+g+'_TK25_s300', 'QBRF_'+g+'_TK15E_s96', 'LXRF_'+g+'_s96']:
        P[k] = predict_subset(f'runs/{k}_last.pt', all_idx)
        report_split(P[k], all_idx, k)

print('\n--- COMBINED ENSEMBLES G5 vs G6 ---')
for g in ['G5', 'G6']:
    pa = make_2a_regw(P[f'PARF_{g}_TK15E_s96'], P[f'PARF_{g}_TK25_s197'])
    pb_3grid = (P[f'QBRF_{g}_TK40E_s300'] + P[f'QBRF_{g}_TK25_s197'] + P[f'QBRF_{g}_TK15E_s96']) / 3.0
    pb_4max  = 0.25 * (P[f'QBRF_{g}_TK40E_s96'] + P[f'QBRF_{g}_TK40E_s197'] + P[f'QBRF_{g}_TK25_s197'] + P[f'QBRF_{g}_TK25_s300'])
    report_split(comb(pa, pb_3grid), all_idx, f'{g} 2A(15+25) + 3B(40_300+25_197+15_96)')
    report_split(comb(pa, pb_4max),  all_idx, f'{g} 2A(15+25) + 4B(2x40 + 2x25)')
"

echo "=== STEP 4: Package RT76a and RT76b and Verify ==="
$PY make_csub6_tkspr.py /workspace/submission_RT76a_g6oof_2a3b_3grid --aw 0.55,0.30,0.55 \
  --a runs/PARF_G6_TK15E_s96_last.pt runs/PARF_G6_TK25_s197_last.pt \
  --b runs/QBRF_G6_TK40E_s300_last.pt runs/QBRF_G6_TK25_s197_last.pt runs/QBRF_G6_TK15E_s96_last.pt
rm -rf /workspace/submission_RT76a_g6oof_2a3b_3grid

$PY make_csub6_tkspr.py /workspace/submission_RT76b_g6oof_2a4b_max --aw 0.55,0.30,0.55 \
  --a runs/PARF_G6_TK15E_s96_last.pt runs/PARF_G6_TK25_s197_last.pt \
  --b runs/QBRF_G6_TK40E_s96_last.pt runs/QBRF_G6_TK40E_s197_last.pt runs/QBRF_G6_TK25_s197_last.pt runs/QBRF_G6_TK25_s300_last.pt
rm -rf /workspace/submission_RT76b_g6oof_2a4b_max

for z in /workspace/submission_RT76a_g6oof_2a3b_3grid.zip /workspace/submission_RT76b_g6oof_2a4b_max.zip; do
  echo "=== CHECK $z ==="
  rm -rf /tmp/chk_rt76 && mkdir -p /tmp/chk_rt76 && unzip -q "$z" -d /tmp/chk_rt76
  $PY check_submission.py /tmp/chk_rt76 40
  rm -rf /tmp/chk_rt76
done

