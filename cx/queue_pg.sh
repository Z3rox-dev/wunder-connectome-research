#!/bin/bash
# Main box: proxy test of a GEN-2 teacher for ALL regimes (first clean local test of gen-2; site BV3GF +.00013).
# Teacher PG = train rows .5 teacher12 + .5 mean(VAkr_s96, VAkr_s197) (in-sample, like BV6), valid rows teacher12.
# VAkrG_s96/s197 = VAkr recipe (kdreg .5,.5,.5,2) with PG -> V2 per regime vs VAkr same seed. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TLG_REGS=0,1,2,3 python teacher_lg.py PG /dev/shm/valid_tch12.npy VAkr_s96 VAkr_s197 > logs/teacher_pg.log 2>&1
H="--addvalid v1 --vrep 3 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchPG.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name VAkrG_s96 $H --seed 96 > logs/VAkrG_s96.log 2>&1 &
sleep 120; python train.py --name VAkrG_s197 $H --seed 197 > logs/VAkrG_s197.log 2>&1 &
wait
python eval_mix.py VAkrG_s96 VAkrG_s197 > logs/pg_eval.log 2>&1
python plots/regime4_v2.py VAkr_s96 VAkrG_s96 > logs/pg_regime.log 2>&1; python plots/regime4_v2.py VAkr_s197 VAkrG_s197 >> logs/pg_regime.log 2>&1
python paired_boot.py VAkr_s96 VAkrG_s96 >> logs/pg_regime.log 2>&1; python paired_boot.py VAkr_s197 VAkrG_s197 >> logs/pg_regime.log 2>&1
echo PG_DONE > logs/queue_pg.out
