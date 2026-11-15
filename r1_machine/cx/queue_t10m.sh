#!/bin/bash
# Main box: bigger unmix minGRU as a teacher10 member. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train.py --name MG10u_d320L4 --cell mingru-H320 --layers 4 --hid 320 --seed 203 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch9.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 > logs/MG10u_d320L4.log 2>&1
python eval_mix.py MG10u_d320L4 UM_s96 > logs/t10m_eval.log 2>&1; echo T10M_DONE
