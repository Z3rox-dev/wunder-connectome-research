#!/bin/bash
# Loss-composition ablation on the U18 recipe (teacher10, unmix), seed 96 paired with UT10_s96: no weighted-corr term (--wcw 0), categorical CE x3 (--dist 3). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --lr 0.001 --unmix 1 --seed 96"
python train.py --name LA_nowc_s96 $B --dist 1.0 --wcw 0 > logs/LA_nowc_s96.log 2>&1 &
sleep 120; python train.py --name LA_ce3_s96 $B --dist 3.0 > logs/LA_ce3_s96.log 2>&1 &
wait
python eval_mix.py LA_nowc_s96 LA_ce3_s96 UT10_s96 > logs/lossab_eval.log 2>&1; python paired_boot.py UT10_s96 LA_nowc_s96 LA_ce3_s96 > logs/lossab_boot.log 2>&1; echo LOSSAB_DONE
