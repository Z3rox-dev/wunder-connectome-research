#!/bin/bash
# Main box (user-approved): BV3R = BV3F recipe with the RECENCY-AWARE teacher targets on valid rows (/dev/shm/valid_tch12R.npy; train rows teacher12).
# 3 students on train + valid x3 (s96/s197 here, s400 on support), then 3-ep KD fine-tune on all valid (lr 2e-4), package + 300-seq check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q RTEACH_DONE logs/queue_rteach.out 2>/dev/null; do sleep 120; done
scp -q -P 44011 /dev/shm/valid_tch12R.npy root@96.241.192.5:/workspace/cx/data/valid_tch12R.npy
ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'cd /workspace/cx/data; ln -sf train_tch12.npy train_tch12R.npy; cd ..; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; nohup python train.py --name BV3R_T12H_s400 --addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12R.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 400 > logs/BV3R_T12H_s400.log 2>&1 && echo BV3RS_DONE > logs/queue_bv3rs.out &' 2>/dev/null
H="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3R_T12H_s96 $H --seed 96 > logs/BV3R_T12H_s96.log 2>&1 &
sleep 120; python train.py --name BV3R_T12H_s197 $H --seed 197 > logs/BV3R_T12H_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV3RS_DONE /workspace/cx/logs/queue_bv3rs.out' 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV3R_T12H_s400_last.pt runs/
F="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 96 197 400; do python train.py --name BV3RF_T12H_s$s $F --init runs/BV3R_T12H_s${s}_last.pt --seed $s > logs/BV3RF_T12H_s$s.log 2>&1; done
python make_csub5.py sub/BV3RF_t12h3 sub/U19_t10x3 runs/BV3RF_T12H_s96_last.pt runs/BV3RF_T12H_s197_last.pt runs/BV3RF_T12H_s400_last.pt > logs/bv3rf_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3RF_t12h3 300 > logs/check_BV3RF_300.log 2>&1
cp sub/BV3RF_t12h3.zip /workspace/submission_BV3RF_ckernel_hier_t12x3_recencyteacher.zip; echo BV3RF_DONE
