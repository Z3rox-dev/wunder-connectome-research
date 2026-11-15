#!/bin/bash
# Main box: longer memory for the large-tick set (proxy, judge large-tick V2 vs VAlx_s96 = sx 256,2048): VAsxL_s96 = VA + --sx 1024,8192 + kdreg. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name VAsxL_s96 --addvalid v1 --vrep 3 --sx 1024,8192 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --seed 96 > logs/VAsxL_s96.log 2>&1
echo SXL_DONE
