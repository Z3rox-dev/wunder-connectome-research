#!/bin/bash
# No-mask-weight version of the U18 student (teacher10, unmix), seeds 96/197 - ready if the site shows that the hidden test mask differs from the valid mask. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name NM10_s96 $B --seed 96 > logs/NM10_s96.log 2>&1 &
sleep 120; python train.py --name NM10_s197 $B --seed 197 > logs/NM10_s197.log 2>&1 &
wait
python eval_mix.py NM10_s96 NM10_s197 UT10_s96 UT10_s197 > logs/nm_eval.log 2>&1; echo NM_DONE
