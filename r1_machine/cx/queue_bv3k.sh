#!/bin/bash
# Main box: BV3K = BV3R2F recipe (normal encoders, strong recency teacher R2, valid x3) + per-regime KD (--kdreg .5,.5,.5,2: 15 small ticks / 60 large tick) + all 10607 train seqs (incl. holdout). s96/s197 here, s400 support; KD fine-tune (same kdreg); package + 300-seq check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3K_s96 $H --seed 96 > logs/BV3K_s96.log 2>&1 &
sleep 120; python train.py --name BV3K_s197 $H --seed 197 > logs/BV3K_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV3KS_DONE /workspace/cx/logs/queue_bv3ks.out' < /dev/null 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV3K_s400_last.pt runs/ < /dev/null
F="--validonly all --kdreg 0.5,0.5,0.5,2 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 96 197 400; do python train.py --name BV3KF_s$s $F --init runs/BV3K_s${s}_last.pt --seed $s > logs/BV3KF_s$s.log 2>&1; done
python make_csub5.py sub/BV3KF_t12h3 sub/U19_t10x3 runs/BV3KF_s96_last.pt runs/BV3KF_s197_last.pt runs/BV3KF_s400_last.pt > logs/bv3kf_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3KF_t12h3 300 > logs/check_BV3KF_300.log 2>&1
cp sub/BV3KF_t12h3.zip /workspace/submission_BV3KF_ckernel_hier_t12x3_kdregime.zip; echo BV3KF_DONE
