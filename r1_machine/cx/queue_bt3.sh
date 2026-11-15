#!/bin/bash
# Main box (after queue_pg.sh + queue_ov1m.sh): LARGE-TICK sweep #3 = longer training of the large set.
# VAlxE20_s96 = VAlx recipe with 20 epochs (vs 14) -> judge V2 large tick vs VAlx_s96. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q PG_DONE logs/queue_pg.out 2>/dev/null; do sleep 60; done
K="--addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96"
python train.py --name VAlxE20_s96 $K --epochs 20 > logs/VAlxE20_s96.log 2>&1
python eval_mix.py VAlxE20_s96 > logs/bt3_eval.log 2>&1; python plots/regime4_v2.py VAlx_s96 VAlxE20_s96 > logs/bt3_regime.log 2>&1
echo BT3_DONE > logs/queue_bt3.out
