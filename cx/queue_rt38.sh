#!/bin/bash
# RT38 = RT37 + RB on the B side (large tick): teacher LTR = 6 LE8RA + 4 LE8TCNRA (same 10-member layout as RT32's LTA) -> lx students
# QR_s96/s197 (--graph 1); RT38 = A PR x2 / B QR x2 + LX_s96 (old teacher kept for B diversity, as in RT32). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
until timeout 40 ssh -p 35768 -o StrictHostKeyChecking=no -o ConnectTimeout=15 root@154.68.174.226 'grep -q TCNR_DONE /workspace/cx/logs/queue_lab.out' 2>/dev/null; do sleep 60; done
for s in 96 197 300 400; do scp -q -P 35768 -o StrictHostKeyChecking=no root@154.68.174.226:/workspace/cx/runs/LE8TCNRA_s$s.pt runs/ < /dev/null; done
ls runs/LE8TCNRA_s{96,197,300,400}.pt || { echo RT38_FAIL >> logs/queue_lab.out; exit 1; }
rm -f /dev/shm/train_tchE8R.npy /dev/shm/valid_tchE8R.npy data/train_tchE8R.npy data/valid_tchE8R.npy      # E8R (RT37 teacher) rebuildable from LE8RA checkpoints; main shm is tight
ln -sf /dev/shm/train_tchLTR.npy data/train_tchLTR.npy; ln -sf /dev/shm/valid_tchLTR.npy data/valid_tchLTR.npy
python teacher.py LTR LE8RA_s96 LE8RA_s197 LE8RA_s300 LE8RA_s400 LE8RA_s500 LE8RA_s600 LE8TCNRA_s96 LE8TCNRA_s197 LE8TCNRA_s300 LE8TCNRA_s400 > logs/teacher_LTR.log 2>&1
grep -q DONE logs/teacher_LTR.log || { echo RT38_FAIL >> logs/queue_lab.out; exit 1; }
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTR.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name QR_s96 $B --seed 96 > logs/QR_s96.log 2>&1 &
sleep 60
python train.py --name QR_s197 $B --seed 197 > logs/QR_s197.log 2>&1 &
wait
python make_csub6.py sub/RT38 --a runs/PR_s96_last.pt runs/PR_s197_last.pt --b runs/QR_s96_last.pt runs/QR_s197_last.pt runs/LX_s96_last.pt > logs/rt38_build.log 2>&1
ref311/bin/python check_submission.py sub/RT38 40 > logs/check_RT38_40.log 2>&1
cp sub/RT38.zip /workspace/submission_RT38_RBteacherAB.zip && echo RT38_DONE >> logs/queue_lab.out
