#!/bin/bash
# RT65 = RT52 with the B (large-tick) teacher rebuilt from label members trained with valid x3 for small ticks but x1 for the large tick
# (--vrepsl 3,1; in-period judge 10-31: members ALL +.0017 4/4, r3 +.0057, r3noc1 +.0008). Members: 6 minGRU (LE8A recipe) + 4 TCN (LE8TCNA recipe)
# -> teacher LTV1 -> QB students (QB recipe) s96/s197 -> F step (QBRF recipe, teacher LTV1) -> package A PARF x2, B QBV1RF x2 + LX_s96F. Marker RT65_DONE/RT65_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
fail() { echo RT65_FAIL >> logs/queue_lab.out; exit 1; }
B="--addvalid all --vrepsl 3,1 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --fast 1 --graph 1"
M="--cell mingru-H192 --layers 2 --hid 192"; T="--cell tcn --hid 256 --layers 11"
for p in "96 197" "300 400" "500 600"; do set -- $p
  python train.py --name LE8AV1_s$1 $B $M --seed $1 > logs/LE8AV1_s$1.log 2>&1 & sleep 60
  python train.py --name LE8AV1_s$2 $B $M --seed $2 > logs/LE8AV1_s$2.log 2>&1 & wait
done
for p in "96 197" "300 400"; do set -- $p
  python train.py --name LE8TCNAV1_s$1 $B $T --seed $1 > logs/LE8TCNAV1_s$1.log 2>&1 & sleep 60
  python train.py --name LE8TCNAV1_s$2 $B $T --seed $2 > logs/LE8TCNAV1_s$2.log 2>&1 & wait
done
for s in 96 197 300 400 500 600; do [ -f runs/LE8AV1_s$s.pt ] || fail; done; for s in 96 197 300 400; do [ -f runs/LE8TCNAV1_s$s.pt ] || fail; done
python teacher.py LTV1 LE8AV1_s96 LE8AV1_s197 LE8AV1_s300 LE8AV1_s400 LE8AV1_s500 LE8AV1_s600 LE8TCNAV1_s96 LE8TCNAV1_s197 LE8TCNAV1_s300 LE8TCNAV1_s400 > logs/teacher_LTV1.log 2>&1 || fail
Q="--subset data/subset_all.npy --addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchLTV1.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --evals 2 --compile 1 --fast 1 --graph 1"
python train.py --name QBV1_s96 $Q --seed 96 > logs/QBV1_s96.log 2>&1 & sleep 60
python train.py --name QBV1_s197 $Q --seed 197 > logs/QBV1_s197.log 2>&1 & wait
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --evals 1 --compile 1 --graph 1 --teacher data/train_tchLTV1.npy"
for s in 96 197; do [ -f runs/QBV1_s${s}_last.pt ] || fail; python train.py --name QBV1RF_s$s $H --init runs/QBV1_s${s}_last.pt --seed 7 > logs/QBV1RF_s$s.log 2>&1; [ -f runs/QBV1RF_s${s}_last.pt ] || fail; done
python make_csub6.py sub/RT65 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QBV1RF_s96_last.pt runs/QBV1RF_s197_last.pt runs/LX_s96F_last.pt > logs/rt65_build.log 2>&1 || fail
ref311/bin/python check_submission.py sub/RT65 40 > logs/check_RT65_40.log 2>&1
cp sub/RT65.zip /workspace/submission_RT65_Bteacher_validx1large.zip && echo RT65_DONE >> logs/queue_lab.out || fail
