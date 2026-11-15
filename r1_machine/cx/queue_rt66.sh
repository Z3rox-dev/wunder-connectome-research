#!/bin/bash
# RT66 = RT52 recipe with HARD-SEQUENCE WEIGHTING at student level (--seqw data/train_seqw_hard1.npy: weight 1..2 by within-regime
# unpredictability rank). Site probe of 'test = harder sequences'. A = PAHRF x2 (E8A teacher, F with E8AR), B = QBHRF x2 (LTA, F with LTAR) + LX_s96F.
# Marker RT66_DONE / RT66_FAIL. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
fail() { echo RT66_FAIL >> logs/queue_lab.out; exit 1; }
W="--seqw data/train_seqw_hard1.npy"
K="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2  --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8A.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1 --fast 1"
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTA.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1 --fast 1"
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1"
python train.py --name PAH_s96 $K $W --seed 96 > logs/PAH_s96.log 2>&1 & sleep 60
python train.py --name PAH_s197 $K $W --seed 197 > logs/PAH_s197.log 2>&1 & wait
python train.py --name QBH_s96 $B $W --seed 96 > logs/QBH_s96.log 2>&1 & sleep 60
python train.py --name QBH_s197 $B $W --seed 197 > logs/QBH_s197.log 2>&1 & wait
for s in 96 197; do [ -s runs/PAH_s${s}_last.pt ] && [ -s runs/QBH_s${s}_last.pt ] || fail; done
for s in 96 197; do
  python train.py --name PAHRF_s$s $H --teacher /dev/shm/train_tchE8AR.npy --init runs/PAH_s${s}_last.pt --seed 7 > logs/PAHRF_s$s.log 2>&1 || fail
  python train.py --name QBHRF_s$s $H --sx 256,2048 --teacher /dev/shm/train_tchLTAR.npy --init runs/QBH_s${s}_last.pt --seed 7 > logs/QBHRF_s$s.log 2>&1 || fail
done
python make_csub6.py sub/RT66 --a runs/PAHRF_s96_last.pt runs/PAHRF_s197_last.pt --b runs/QBHRF_s96_last.pt runs/QBHRF_s197_last.pt runs/LX_s96F_last.pt > logs/rt66_build.log 2>&1 || fail
ref311/bin/python check_submission.py sub/RT66 40 > logs/check_RT66_40.log 2>&1
cp sub/RT66.zip /workspace/submission_RT66_hardseqweight.zip && echo RT66_DONE >> logs/queue_lab.out || fail
