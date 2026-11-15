#!/bin/bash
# E5 chain retry (s700-900 ckpts fetched from s2).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
python eval_mix.py LE5F_s700 LE5F_s800 LE5F_s900 > logs/e5_eval.log 2>&1
E5=LE5F_s700+LE5F_s800+LE5F_s900+LE5F_s1000+LE5F_s1100+LE5F_s1200; E8=LE8F_s96+LE8F_s197+LE8F_s300+LE8F_s400+LE8F_s500+LE8F_s600
python plots/v2ens.py $E5 $E8 > logs/e5_teacher.log 2>&1
python teacher.py E5 LE5F_s700 LE5F_s800 LE5F_s900 LE5F_s1000 LE5F_s1100 LE5F_s1200 > logs/teacher_E5.log 2>&1
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE5.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1"
ln -sf /dev/shm/train_tchE5.npy data/train_tchE5.npy; ln -sf /dev/shm/valid_tchE5.npy data/valid_tchE5.npy
python train.py --name STE5_s96 $SK --seed 96 > logs/STE5_s96.log 2>&1 &
sleep 60
python train.py --name STE5_s197 $SK --seed 197 > logs/STE5_s197.log 2>&1 &
wait
python eval_mix.py STE5_s96 STE5_s197 > logs/ste5_eval.log 2>&1
{ cat logs/e5_teacher.log; python plots/v2abs.py STE5_s96 STE5_s197 STE8_s96 STE8_s197 STE8_s300 STE8_s400; python plots/v2ens.py STE5_s96+STE5_s197 STE8_s96+STE8_s197 STE8_s300+STE8_s400; } > logs/e5.log 2>&1
echo E5B_DONE >> logs/queue_lab.out
