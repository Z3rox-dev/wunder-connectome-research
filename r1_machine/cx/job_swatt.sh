#!/bin/bash
# SWA under PERIOD SHIFT (support-3): train-only teacher TT4 = LE8TF2 s900-1200 (train-only label members) -> train-only kr students (--vrep 0)
# with/without --swa 0.4 (STT / STTW, s96/s197), judged on ALL valid (later period, never seen). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py TT4 LE8TF2_s900 LE8TF2_s1000 LE8TF2_s1100 LE8TF2_s1200 > logs/teacher_TT4.log 2>&1
grep -q DONE logs/teacher_TT4.log || { echo SWATT_FAIL >> logs/queue_lab.out; exit 1; }
SK="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchTT4.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 2 --graph 1"
for s in 96 197; do
  python train.py --name STT_s$s $SK --seed $s > logs/STT_s$s.log 2>&1 &
  sleep 60
  python train.py --name STTW_s$s $SK --swa 0.4 --seed $s > logs/STTW_s$s.log 2>&1 &
  wait
done
python eval_mix.py STT_s96 STT_s197 STTW_s96_swa STTW_s197_swa STTW_s96 STTW_s197 > logs/swatt.log 2>&1
echo SWATT_DONE >> logs/queue_lab.out
