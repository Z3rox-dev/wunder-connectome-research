#!/bin/bash
# Support box 2 (after VAkr25 pair): LARGE-TICK sweep #2 = bigger large set. VAlxH256_s96 = VAlx recipe with hid 256 (vs 192) -> V2 large tick vs VAlx_s96.
# Runs next to queue_s2b.sh (VAlxO_s197). Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q S2A_DONE logs/queue_s2a.out 2>/dev/null && grep -q KR25B_DONE logs/queue_kr25b.out 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H256 --layers 2 --hid 256 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAlxH256_s96 $K > logs/VAlxH256_s96.log 2>&1
python eval_mix.py VAlxH256_s96 > logs/bt2_eval.log 2>&1; python plots/regime4_v2.py VAlx_s96 VAlxH256_s96 > logs/bt2_regime.log 2>&1
echo BT2_DONE > logs/queue_bt2.out
