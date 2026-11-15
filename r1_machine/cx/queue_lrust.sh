#!/bin/bash
# LRU STUDENT test (main, after LRUINIT_DONE): lx students of teacher LTLL with an LRU cell sized like a minGRU-192 in streaming cost
# (lru-N96, d192, 2 layers ~0.85x the C-kernel MACs) -> STLTLR s96/s197 vs minGRU STLTL (r3 .4385/.4371; quiet .3525/.3449). Decides whether an
# LRU C kernel for B students is worth building. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
until grep -qx LRUINIT_DONE logs/queue_lab.out && grep -qx RT44_DONE logs/queue_lab.out; do sleep 60; done
rm -f /dev/shm/train_tchLTL.npy /dev/shm/valid_tchLTL.npy       # RT42-44 built; LTL rebuildable from checkpoints
for f in train_tchLTLL.npy valid_tchLTLL.npy; do scp -q -P 7774 -o StrictHostKeyChecking=no root@142.115.153.129:/workspace/cx/data/$f /dev/shm/ < /dev/null; done
for n in STLT_s96 STLT_s197 STLTL_s96 STLTL_s197; do scp -q -P 7774 -o StrictHostKeyChecking=no root@142.115.153.129:/workspace/cx/runs/$n.pt runs/ < /dev/null; done
ls /dev/shm/train_tchLTLL.npy runs/STLTL_s96.pt || { echo LRUST_FAIL >> logs/queue_lab.out; exit 1; }
SK="--addvalid v1 --vrep 3 --cell lru-N96 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTLL.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 4 --graph 1 --sx 256,2048"
for s in 96 197; do python train.py --name STLTLR_s$s $SK --seed $s > logs/STLTLR_s$s.log 2>&1; done
python eval_mix.py STLTLR_s96 STLTLR_s197 STLTL_s96 STLTL_s197 > logs/lrust_eval.log 2>&1
{ python plots/v2abs.py STLTLR_s96 STLTLR_s197 STLTL_s96 STLTL_s197; python plots/v2ens.py STLTLR_s96+STLTLR_s197 STLTL_s96+STLTL_s197 STLTL_s96+STLTL_s197+STLTLR_s96; python plots/lru_where.py STLTLR_s96 STLTLR_s197 STLTL_s96 STLTL_s197; } > logs/lrust.log 2>&1
echo LRUST_DONE >> logs/queue_lab.out
