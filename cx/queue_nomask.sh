#!/bin/bash
# A13 recipe without predicted-mask loss weights (FAQ: test mask may select different moments than the valid mask). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name MG8_nomask --cell mingru-H192 --layers 2 --hid 192 --seed 141 --bs 16 --chunk 1000 --epochs 14 --teacher data/train_tch8.npy --kd 30 --dist 1.0 --lr 0.001 > logs/MG8_nomask.log 2>&1
python eval_mix.py MG8_nomask MG8_d192L2_e14 MG8_d192L2_e14s2 > logs/nomask_eval.log 2>&1; echo NOMASK_DONE
