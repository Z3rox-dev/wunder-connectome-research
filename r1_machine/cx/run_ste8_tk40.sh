#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

echo "=== STEP 0: Evaluate new QBRF_G3_TK40E_s300 (3rd seed of Side B 40-bin Dual-Grid) on Full Valid ==="
/venv/main/bin/python -c "
import os, sys, numpy as np
os.environ['CX_FASTSCAN'] = '1'
sys.path.insert(0, '/workspace/cx')
from build_tchg4_oof import predict_subset, report_split, VX

all_idx = np.arange(len(VX))
p96  = predict_subset('/workspace/cx/runs/QBRF_G3_TK40E_s96_last.pt', all_idx)
p197 = predict_subset('/workspace/cx/runs/QBRF_G3_TK40E_s197_last.pt', all_idx)
p300 = predict_subset('/workspace/cx/runs/QBRF_G3_TK40E_s300_last.pt', all_idx)
p25  = predict_subset('/workspace/cx/runs/QBRF_G3_TK25_s197_last.pt', all_idx)
plx  = predict_subset('/workspace/cx/runs/LX_s96F_last.pt', all_idx)

report_split(p96,  all_idx, 'QBRF_G3_TK40E_s96')
report_split(p197, all_idx, 'QBRF_G3_TK40E_s197')
report_split(p300, all_idx, 'QBRF_G3_TK40E_s300 (NEW!)')
report_split((p96+p197)/2, all_idx, '2x QBRF_G3_TK40E (s96+s197)')
report_split((p96+p197+p300)/3, all_idx, '3x QBRF_G3_TK40E (s96+s197+s300)')
report_split((p96+p197+p25+plx)/4, all_idx, 'RT74b Side B (40_96+40_197+25_197+LX)')
report_split((p96+p197+p300+plx)/4, all_idx, 'NEW 4B (3x40 + LX)')
report_split((p96+p300+p25+plx)/4, all_idx, 'NEW 4B (40_96+40_300+25_197+LX)')
"

ln -sf /dev/shm/train_tchE8.npy /dev/shm/train_tchE8_v2.npy
ln -sf /dev/shm/xv_XV2M.npy /dev/shm/valid_tchE8_v2.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTA_v1.npy
ln -sf /dev/shm/xv_XV1M.npy /dev/shm/valid_tchLTA_v1.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchLTA_v2.npy
ln -sf /dev/shm/xv_XV2M.npy /dev/shm/valid_tchLTA_v2.npy

COMMON="--epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1 --tick 5 --nb 40"

echo "=== 1/4 STE8TK40_s197 (addvalid v1 -> 100% OOF on V2, Dual-Grid 40-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8TK40_s197 $COMMON --addvalid v1 --teacher data/train_tchE8.npy --seed 197 > logs/STE8TK40_s197.log 2>&1
grep EVAL logs/STE8TK40_s197.log

echo "=== 2/4 STE8LTK40_s96 (addvalid v1 -> 100% OOF on V2, Side B sx 256,2048 Dual-Grid 40-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8LTK40_s96 $COMMON --addvalid v1 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v1.npy --seed 96 > logs/STE8LTK40_s96.log 2>&1
grep EVAL logs/STE8LTK40_s96.log

echo "=== 3/4 STE8V2TK40_p_s96 (addvalid v2 -> 100% OOF on V1, Dual-Grid 40-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2TK40_p_s96 $COMMON --addvalid v2 --teacher /dev/shm/train_tchE8_v2.npy --seed 96 > logs/STE8V2TK40_p_s96.log 2>&1
grep EVAL logs/STE8V2TK40_p_s96.log

echo "=== 4/4 STE8V2LTK40_p_s96 (addvalid v2 -> 100% OOF on V1, Side B sx 256,2048 Dual-Grid 40-bin, kd=30) ==="
/venv/main/bin/python train.py --name STE8V2LTK40_p_s96 $COMMON --addvalid v2 --sx 256,2048 --teacher /dev/shm/train_tchLTA_v2.npy --seed 96 > logs/STE8V2LTK40_p_s96.log 2>&1
grep EVAL logs/STE8V2LTK40_p_s96.log

echo "ALL 4 PURE STE8 40-BIN OOF TEACHERS COMPLETE!"
