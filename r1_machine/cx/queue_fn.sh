#!/bin/bash
# Main box: FINAL-candidate track FN (narrow encoders for time margin; all train seqs incl. holdout; valid x3; strong recency teacher R2; kd 30) s96/s197 here + s400 on support, then 3-ep KD fine-tune on all valid, package + 300-seq check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
H="--subset data/subset_all.npy --addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 32 --hier 96"
python train.py --name FN_s96 $H --seed 96 > logs/FN_s96.log 2>&1 &
sleep 120; python train.py --name FN_s197 $H --seed 197 > logs/FN_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q FNS_DONE /workspace/cx/logs/queue_fns.out' < /dev/null 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/FN_s400_last.pt runs/ < /dev/null
F="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --kd 30 --dist 1.0 --unmix 1 --sside 32 --hier 96"
for s in 96 197 400; do python train.py --name FNF_s$s $F --init runs/FN_s${s}_last.pt --seed $s > logs/FNF_s$s.log 2>&1; done
python make_csub5.py sub/FNF_t12hn3 sub/U19_t10x3 runs/FNF_s96_last.pt runs/FNF_s197_last.pt runs/FNF_s400_last.pt > logs/fnf_build.log 2>&1
ref311/bin/python check_submission.py sub/FNF_t12hn3 300 > logs/check_FNF_300.log 2>&1
cp sub/FNF_t12hn3.zip /workspace/submission_FNF_ckernel_narrow_t12x3_alltrain_recencyteacher.zip; echo FNF_DONE
