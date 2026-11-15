#!/bin/bash
# Main box: resume of queue_bv3r2.sh (it hung on the remote launch, whose subshell kept the ssh channel open). Strong recency teacher /dev/shm/valid_tch12R2.npy is built (fold weight 1.0).
# BV3R2 students s96/s197 here; s400 already running on support (writes logs/queue_bv3r2s.out BV3R2S_DONE there). Then KD fine-tune + package. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3R2_T12H_s96 $H --seed 96 > logs/BV3R2_T12H_s96.log 2>&1 &
sleep 120; python train.py --name BV3R2_T12H_s197 $H --seed 197 > logs/BV3R2_T12H_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV3R2S_DONE /workspace/cx/logs/queue_bv3r2s.out' < /dev/null 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV3R2_T12H_s400_last.pt runs/ < /dev/null
F="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 96 197 400; do python train.py --name BV3R2F_T12H_s$s $F --init runs/BV3R2_T12H_s${s}_last.pt --seed $s > logs/BV3R2F_T12H_s$s.log 2>&1; done
python make_csub5.py sub/BV3R2F_t12h3 sub/U19_t10x3 runs/BV3R2F_T12H_s96_last.pt runs/BV3R2F_T12H_s197_last.pt runs/BV3R2F_T12H_s400_last.pt > logs/bv3r2f_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3R2F_t12h3 300 > logs/check_BV3R2F_300.log 2>&1
cp sub/BV3R2F_t12h3.zip /workspace/submission_BV3R2F_ckernel_hier_t12x3_strongrecencyteacher.zip; echo BV3R2F_DONE
