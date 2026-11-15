#!/bin/bash
# Is the teacher ceiling a training-budget artefact? Long run: minGRU 3x256 unmix, teacher10, 30 epochs. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name MG12u_d256L3_e30 --cell mingru-H256 --layers 3 --hid 256 --seed 221 --bs 16 --chunk 1000 --epochs 30 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 > logs/MG12u_d256L3_e30.log 2>&1
python eval_mix.py MG12u_d256L3_e30 MG11u_d256L3 > logs/long_eval.log 2>&1; echo LONG_DONE
