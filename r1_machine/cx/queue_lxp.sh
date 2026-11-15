#!/bin/bash
# Main box (after LX_s300): proxy check of the LARGE-SET recipe: VAlx_s96 = VA (train + V1 x3, teacher12) + --sx 256,2048 + --kdreg .5,.5,.5,2 -> judge large-tick V2 vs VAsx_s96 / VAkr_s96 / VA_s96. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q LX2_DONE logs/queue_lx2.out 2>/dev/null; do sleep 120; done
python train.py --name VAlx_s96 --addvalid v1 --vrep 3 --sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96 > logs/VAlx_s96.log 2>&1
python eval_mix.py VAlx_s96 > logs/lxp_eval.log 2>&1; python plots/regime_v2.py VA_s96 VAlx_s96 VAsx_s96 VAkr_s96 > logs/lxp_regime.log 2>&1; echo LXP_DONE
