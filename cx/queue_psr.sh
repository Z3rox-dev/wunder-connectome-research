#!/bin/bash
# Main box: PS_RND_s96 (random regime-stratified half of train) after BV10 (main) finishes; pair of PS_OLD_s96 (support). Then eval both. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q BV10M_DONE logs/queue_bv10.out 2>/dev/null; do sleep 60; done
python train.py --name PS_RND_s96 --subset data/subset_rnd_strat.npy --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96 > logs/PS_RND_s96.log 2>&1
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q PSO_DONE /workspace/cx/logs/queue_ps.out' 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/PS_OLD_s96.pt runs/
python eval_mix.py PS_OLD_s96 PS_RND_s96 > logs/ps_eval.log 2>&1; python paired_boot.py PS_RND_s96 PS_OLD_s96 > logs/ps_boot.log 2>&1; echo PS_DONE
