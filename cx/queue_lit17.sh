#!/bin/bash
# Main box after HIER96_DONE: activity-matched sequence weighting (large-tick sequences weighted by valid/train density ratio of the per-seq quote-change rate, clipped .25..5; other regimes 1) on the HIER recipe, seeds 96/197, paired with HIER twins. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q HIER96_DONE logs/queue_lit15.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seqw data/train_seqw_qrate.npy"
python train.py --name QW_s96 $B --seed 96 > logs/QW_s96.log 2>&1 &
sleep 120; python train.py --name QWh_s96 $B --seed 96 --seqwpow 0.5 > logs/QWh_s96.log 2>&1 &
wait
python eval_mix.py QW_s96 QWh_s96 HIER_s96 > logs/qw_eval.log 2>&1
python paired_boot.py HIER_s96 QW_s96 QWh_s96 > logs/qw_boot1.log 2>&1
for n in QW_s96 QW_s197 HIER_s96 HIER_s197; do :; done; python plots/regime_gain.py HIER_s96 QW_s96 QWh_s96 > logs/qw_regime.log 2>&1; echo QW_DONE
