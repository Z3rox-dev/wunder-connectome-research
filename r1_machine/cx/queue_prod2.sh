#!/bin/bash
# PRODUCTION students + package RT29: A = PA_s96/s197 (kr recipe, E8A teacher, all train + ALL valid x3) here; B = PB_s96/s197 (LX recipe, E8A) on
# support-2 + RT2's LX_s96/s197 (teacher12R2) -> sub/RT29, 40-seq official check, /workspace/submission_RT29_E8teacher_A2_B2plusLX2.zip. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q PROD1_DONE logs/queue_lab.out 2>/dev/null; do sleep 60; done
H="-p 7774 -o StrictHostKeyChecking=no"; IP=root@142.115.153.129
scp -q -P 7774 -o StrictHostKeyChecking=no /dev/shm/train_tchE8A.npy /dev/shm/valid_tchE8A.npy job_s2p.sh $IP:/dev/shm/ < /dev/null
timeout 60 ssh $H $IP "mv /dev/shm/job_s2p.sh /workspace/cx/; cd /workspace/cx; nohup ./job_s2p.sh > /dev/null 2>&1 < /dev/null &" < /dev/null
A="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchE8A.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
for s in 96 197; do python train.py --name PA_s$s $A --seed $s > logs/PA_s$s.log 2>&1; done
until timeout 30 ssh $H $IP "grep -q PB_DONE /workspace/cx/logs/queue_lab.out" < /dev/null 2>/dev/null; do sleep 60; done
for s in 96 197; do scp -q -P 7774 -o StrictHostKeyChecking=no $IP:/workspace/cx/runs/PB_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT29 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/PB_s96_last.pt runs/PB_s197_last.pt runs/LX_s96_last.pt runs/LX_s197_last.pt > logs/rt29_build.log 2>&1
ref311/bin/python check_submission.py sub/RT29 40 > logs/check_RT29_40.log 2>&1
cp sub/RT29.zip /workspace/submission_RT29_E8teacher_A2_B2plusLX2.zip; echo RT29_DONE >> logs/queue_lab.out
