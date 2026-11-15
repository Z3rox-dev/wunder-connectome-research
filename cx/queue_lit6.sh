#!/bin/bash
# Main box after SH_DONE (provisional, 2-job policy): shared-encoder width study SE192_s96 (--senc 192) + SE64_s96 (--senc 64), paired with UT10_s96. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q SH_DONE logs/queue_lit5.out 2>/dev/null; do sleep 300; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name SE192_s96 $B --senc 192 > logs/SE192_s96.log 2>&1 &
sleep 120; python train.py --name SE64_s96 $B --senc 64 > logs/SE64_s96.log 2>&1 &
wait
python eval_mix.py SE192_s96 SE64_s96 SENC_s96 UT10_s96 > logs/se_eval.log 2>&1; python paired_boot.py UT10_s96 SE192_s96 SE64_s96 SENC_s96 > logs/se_boot.log 2>&1; echo SE_DONE
