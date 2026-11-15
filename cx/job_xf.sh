#!/bin/bash
# XF: clean local test of CROSS-FITTED (honest) vs IN-SAMPLE valid KD targets (hypothesis behind the site-proven R step and the LX effect).
# Label members on train + V1a x3 / train + V1b x3 (V1 halves) -> V1b / V1a targets; teacher E8X = E8 (6 LE8F) with V1 rows cross-fitted;
# kr students STE8X s96/197/300/400 (fast+graph) vs STE8 (same seeds, in-sample V1 targets); judge V2 (never seen). Writes XF_DONE / XF_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_NOPIN=1 CX_FASTSCAN=1
fail() { echo "XF_FAIL $1" >> logs/xf.log; echo XF_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchE8.npy data/train_tchE8.npy; ln -sf /dev/shm/valid_tchE8.npy data/valid_tchE8.npy
python teacher.py E8 LE8F_s96 LE8F_s197 LE8F_s300 LE8F_s400 LE8F_s500 LE8F_s600 > logs/teacher_E8.log 2>&1 &
TP=$!
L="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --graph 1 --vrep 3"
for p in "a:96 b:96" "a:197 b:197" "a:300 b:300"; do
  for j in $p; do IFS=: read h s <<< "$j"; python train.py --name LE8V1${h}_s$s $L --addvalid v1$h --seed $s > logs/LE8V1${h}_s$s.log 2>&1 & sleep 60; done; wait
done
wait $TP; grep -q "^train 9" logs/teacher_E8.log || [ -s /dev/shm/train_tchE8.npy ] || fail teacher
for h in a b; do for s in 96 197 300; do [ -f runs/LE8V1${h}_s$s.pt ] || fail member; done; done
python xfit_valid.py XV1A LE8V1a_s96 LE8V1a_s197 LE8V1a_s300 > logs/xf_xa.log 2>&1 || fail xfa
python xfit_valid.py XV1B LE8V1b_s96 LE8V1b_s197 LE8V1b_s300 > logs/xf_xb.log 2>&1 || fail xfb
python - > logs/xf_build.log 2>&1 <<'PY' || fail compose
import sys, numpy as np; sys.path.insert(0, '/workspace/cx'); from common import *
sp = splits(); v1 = sp['v1']; a, b = v1[0::2], v1[1::2]
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
V = np.array(np.load('/dev/shm/valid_tchE8.npy')); XA = np.load('/dev/shm/xv_XV1A.npy'); XB = np.load('/dev/shm/xv_XV1B.npy')
ins = score(np.asarray(VY[v1]), V[v1].astype(np.float32), np.asarray(VM[v1]))[0]
V[b] = XA[b]; V[a] = XB[a]
xf = score(np.asarray(VY[v1]), V[v1].astype(np.float32), np.asarray(VM[v1]))[0]
np.save('/dev/shm/valid_tchE8X.npy', V); print(f'V1 targets: in-sample E8 {ins:.4f} | cross-fitted {xf:.4f}'); print('DONE')
PY
ln -sf /dev/shm/train_tchE8.npy /dev/shm/train_tchE8X.npy
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8X.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --fast 1 --graph 1"
for p in "96 197" "300 400"; do set -- $p
  python train.py --name STE8X_s$1 $SK --seed $1 > logs/STE8X_s$1.log 2>&1 & sleep 60
  python train.py --name STE8X_s$2 $SK --seed $2 > logs/STE8X_s$2.log 2>&1 & wait
done
for s in 96 197 300 400; do [ -f runs/STE8X_s$s.pt ] || fail student; done
python eval_mix.py STE8X_s96 STE8X_s197 STE8X_s300 STE8X_s400 > /dev/null 2>&1
{ cat logs/xf_build.log; python plots/v2abs.py STE8X_s96 STE8X_s197 STE8X_s300 STE8X_s400; python plots/v2ens.py STE8X_s96+STE8X_s197 STE8X_s300+STE8X_s400; } >> logs/xf.log 2>&1
echo XF_DONE >> logs/queue_lab.out
