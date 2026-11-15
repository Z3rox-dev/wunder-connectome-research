#!/bin/bash
# RT37 = RT32 with the A side (small ticks) distilled from the RB teacher E8R (6 production RB label members LE8RA, s2 + s3), B side unchanged
# (QB_s96/s197 + LX_s96) -> isolates the site effect of Rao-Blackwellised label members. Students PR_s96/s197 = PA recipe + --graph 1.
# Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
q() { timeout 40 ssh -p $1 -o StrictHostKeyChecking=no -o ConnectTimeout=15 $2 "$3" 2>/dev/null; }
until q 7774 root@142.115.153.129 'grep -q RBP_DONE /workspace/cx/logs/queue_lab.out' && q 15893 root@183.88.235.132 'grep -q RBP_DONE /workspace/cx/logs/queue_lab.out'; do sleep 60; done
for s in 96 197 300; do scp -q -P 7774 -o StrictHostKeyChecking=no root@142.115.153.129:/workspace/cx/runs/LE8RA_s$s.pt runs/ < /dev/null; done
for s in 400 500 600; do scp -q -P 15893 -o StrictHostKeyChecking=no root@183.88.235.132:/workspace/cx/runs/LE8RA_s$s.pt runs/ < /dev/null; done
ls runs/LE8RA_s{96,197,300,400,500,600}.pt || { echo RT37_FAIL >> logs/queue_lab.out; exit 1; }
ln -sf /dev/shm/train_tchE8R.npy data/train_tchE8R.npy; ln -sf /dev/shm/valid_tchE8R.npy data/valid_tchE8R.npy
python teacher.py E8R LE8RA_s96 LE8RA_s197 LE8RA_s300 LE8RA_s400 LE8RA_s500 LE8RA_s600 > logs/teacher_E8R.log 2>&1
grep -q DONE logs/teacher_E8R.log || { echo RT37_FAIL >> logs/queue_lab.out; exit 1; }
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8R.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name PR_s96 $A --seed 96 > logs/PR_s96.log 2>&1 &
sleep 60
python train.py --name PR_s197 $A --seed 197 > logs/PR_s197.log 2>&1 &
wait
python make_csub6.py sub/RT37 --a runs/PR_s96_last.pt runs/PR_s197_last.pt --b runs/QB_s96_last.pt runs/QB_s197_last.pt runs/LX_s96_last.pt > logs/rt37_build.log 2>&1
ref311/bin/python check_submission.py sub/RT37 40 > logs/check_RT37_40.log 2>&1
cp sub/RT37.zip /workspace/submission_RT37_RBteacherA_B32.zip && echo RT37_DONE >> logs/queue_lab.out
