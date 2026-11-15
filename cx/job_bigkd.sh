#!/bin/bash
# 2026-11-08: BIG KD student (512x2) of the train-only teacher ETT with the STETT recipe (14 ep, kd 30, sx) vs STETT_s96 (192x2): does capacity help when targets are denoised?
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -qx BIG2_DONE logs/queue_e8b.out 2>/dev/null; do pgrep -f '^/bin/bash ./job_big2.sh' > /dev/null || break; sleep 60; done
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --layers 2 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --graph 1"
python train.py --name BIGKD_s96 $X --cell mingru-H512 --hid 512 --lr 0.0005 --wd 0.05 --seed 96 > logs/BIGKD_s96.log 2>&1
grep -q 'DONE best' logs/BIGKD_s96.log && echo BIGKD_OK >> logs/queue_e8b.out || echo BIGKD_FAIL >> logs/queue_e8b.out
