#!/bin/bash
# Third/fourth LRU students for the routed C set: rebuild teacher LTL (6 LE8A + 4 LE8TCNA + 4 LE8LRUA) in /dev/shm, then QLR_s300 (main) and
# QLR_s400 (s3, teacher copied), same recipe as QLR_s96/s197; then F step (QLRF) like RT56c. Writes QLR34_DONE / QLR34_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
fail() { echo "QLR34_FAIL $1" >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchLTL.npy data/train_tchLTL.npy; ln -sf /dev/shm/valid_tchLTL.npy data/valid_tchLTL.npy
python teacher.py LTL LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 LE8LRUA_s96 LE8LRUA_s197 LE8LRUA_s300 LE8LRUA_s400 > logs/teacher_LTL3.log 2>&1 || fail teacher
grep -q DONE logs/teacher_LTL3.log || fail teacher
S3="ssh -o StrictHostKeyChecking=no -p 15893 root@183.88.235.132"
scp -q -o StrictHostKeyChecking=no -P 15893 /dev/shm/train_tchLTL.npy /dev/shm/valid_tchLTL.npy root@183.88.235.132:/dev/shm/ || fail copy
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTL.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 0 --evals 2 --fast 1 --graph 1"
$S3 "cd /workspace/cx; source /venv/main/bin/activate; export CX_NOPIN=1 CX_FASTSCAN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; (setsid nohup python train.py --name QLR_s400 $B --seed 400 > logs/QLR_s400.log 2>&1 < /dev/null &)" 2>/dev/null
python train.py --name QLR_s300 $B --seed 300 > logs/QLR_s300.log 2>&1 || fail s300
until $S3 'grep -q "^DONE best" /workspace/cx/logs/QLR_s400.log' 2>/dev/null; do sleep 60; done
scp -q -o StrictHostKeyChecking=no -P 15893 root@183.88.235.132:/workspace/cx/runs/QLR_s400_last.pt runs/ || fail fetch
H="--validonly all --epochs 3 --lr 0.0002 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 0 --graph 1 --sx 256,2048"
for s in 300 400; do python train.py --name QLRF_s$s $H --teacher /dev/shm/train_tchLTLR.npy --init runs/QLR_s${s}_last.pt --seed 7 > logs/QLRF_s$s.log 2>&1 || fail f$s; done
for v in b c; do
  if [ $v = b ]; then C="runs/QLR_s96_last.pt runs/QLR_s197_last.pt runs/QLR_s300_last.pt runs/QLR_s400_last.pt"; else C="runs/QLRF_s96_last.pt runs/QLRF_s197_last.pt runs/QLRF_s300_last.pt runs/QLRF_s400_last.pt"; fi
  C1_PROBE=runs/c1_probe500.npz python make_csub9.py sub/RT56${v}4 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QBRF_s96_last.pt runs/QBRF_s197_last.pt runs/LX_s96F_last.pt --c $C > logs/rt56${v}4_build.log 2>&1 || fail build$v
  ref311/bin/python check_submission.py sub/RT56${v}4 40 > logs/check_RT56${v}4_40.log 2>&1 || fail check$v
done
cp sub/RT56b4.zip /workspace/submission_RT56b4_c1routing_4LRU.zip; cp sub/RT56c4.zip /workspace/submission_RT56c4_c1routing_4LRU_recency.zip
echo QLR34_DONE >> logs/queue_lab.out
