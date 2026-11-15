#!/bin/bash
# Main box: BV3G = BV3F recipe (normal encoders, fit + valid x3, kd30) with SECOND-GENERATION recency targets (train rows .5 teacher12 + .5 BV6 recency models; valid rows R2 cross-fitted). s96/s197 main after the FN students, s400 support after FN_s400; KD fine-tune; package + 300-seq check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q TG_DONE /workspace/cx/logs/queue_tg.out' < /dev/null 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/data/train_tchG.npy /dev/shm/train_tchG.npy < /dev/null; scp -q -P 44011 root@96.241.192.5:/workspace/cx/data/valid_tchG.npy /dev/shm/valid_tchG.npy < /dev/null
until grep -q FNF_DONE logs/queue_fn.out 2>/dev/null; do sleep 120; done
ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'cd /workspace/cx; nohup bash -c "source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; python train.py --name BV3G_T12H_s400 --addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchG.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 400 > logs/BV3G_T12H_s400.log 2>&1; echo BV3GS_DONE > logs/queue_bv3gs.out" > /dev/null 2>&1 < /dev/null &' < /dev/null
H="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchG.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name BV3G_T12H_s96 $H --seed 96 > logs/BV3G_T12H_s96.log 2>&1 &
sleep 120; python train.py --name BV3G_T12H_s197 $H --seed 197 > logs/BV3G_T12H_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV3GS_DONE /workspace/cx/logs/queue_bv3gs.out' < /dev/null 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV3G_T12H_s400_last.pt runs/ < /dev/null
F="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tchG.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128"
for s in 96 197 400; do python train.py --name BV3GF_T12H_s$s $F --init runs/BV3G_T12H_s${s}_last.pt --seed $s > logs/BV3GF_T12H_s$s.log 2>&1; done
python make_csub5.py sub/BV3GF_t12h3 sub/U19_t10x3 runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt runs/BV3GF_T12H_s400_last.pt > logs/bv3gf_build.log 2>&1
ref311/bin/python check_submission.py sub/BV3GF_t12h3 300 > logs/check_BV3GF_300.log 2>&1
cp sub/BV3GF_t12h3.zip /workspace/submission_BV3GF_ckernel_hier_t12x3_gen2recency.zip; echo BV3GF_DONE
