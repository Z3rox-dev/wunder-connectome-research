#!/bin/bash
# Main box: big unmix models distilled from teacher10 (members for teacher11). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T10="--maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --epochs 14"
python train.py --name MG11u_d256L3 --cell mingru-H256 --layers 3 --hid 256 --seed 211 --bs 16 --chunk 1000 $T10 > logs/MG11u_d256L3.log 2>&1 &
sleep 300; python train.py --name G11u_tcn256 --cell tcn --layers 11 --hid 256 --seed 212 $T10 > logs/G11u_tcn256.log 2>&1 &
wait
python eval_mix.py MG11u_d256L3 G11u_tcn256 UT10_s96 > logs/t11m_eval.log 2>&1; echo T11M_DONE
