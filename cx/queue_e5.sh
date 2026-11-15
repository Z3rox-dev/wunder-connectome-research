#!/bin/bash
# HYPOTHESIS (RT29 precedent: 14 -> 8 epochs = site +.0012 via less memorisation): an even less memorised A teacher (5-epoch label members) transfers better.
# LE5F s1000/1100/1200 (LE8F recipe at 5 ep, --graph 1) + existing s700/800/900 -> teacher E5 vs E8 (small ticks) -> kr students STE5 s96/s197 vs STE8 (4 seeds).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
for p in "1000 1100" "1200 0"; do set -- $p
  ./queue_lab.sh LE5F 0 "--epochs 5 --graph 1 --teacher data/train_tch10.npy" $1 &
  [ "$2" != 0 ] && { sleep 45; ./queue_lab.sh LE5F 0 "--epochs 5 --graph 1 --teacher data/train_tch10.npy" $2 & }
  wait
done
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
echo E5_DONE >> logs/queue_lab.out
