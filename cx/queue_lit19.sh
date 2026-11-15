#!/bin/bash
# Main box after T12H2_DONE: QWh_s197 (replica of the mild activity weighting on the HIER recipe, pair HIER_s197) + T12H_s500 (5th teacher12 HIER student). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q T12H2_DONE logs/queue_lit18.out 2>/dev/null; do sleep 120; done
H="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name QWh_s197 $H --teacher data/train_tch10.npy --seed 197 --seqw data/train_seqw_qrate.npy --seqwpow 0.5 > logs/QWh_s197.log 2>&1 &
sleep 120; python train.py --name T12H_s500 $H --teacher /dev/shm/train_tch12.npy --seed 500 > logs/T12H_s500.log 2>&1 &
wait
python eval_mix.py QWh_s197 HIER_s197 T12H_s500 UT10_s500 > logs/lit19_eval.log 2>&1
python paired_boot.py HIER_s197 QWh_s197 > logs/lit19_boot1.log 2>&1; python paired_boot.py UT10_s500 T12H_s500 > logs/lit19_boot2.log 2>&1; python plots/regime_gain.py HIER_s197 QWh_s197 > logs/lit19_regime.log 2>&1; echo LIT19_DONE
