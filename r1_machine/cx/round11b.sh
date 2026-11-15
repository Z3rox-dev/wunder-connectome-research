#!/bin/bash
# Retry of round11 after the teacher OOM: every GPU step waits for free memory. Does NOT stop the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
waitfree 7000
python teacher.py 5 BG1_gru384 BG2_tcn192 BG3_tf BG5_tf384 BG6_tcn256 C3 > logs/teacher5.log 2>&1
grep -q DONE logs/teacher5.log || { echo TEACHER_FAILED; exit 1; }
M="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0"
waitfree 9000
python train.py --name G5_tcn192 --cell tcn --layers 11 --hid 192 --lr 0.001 --seed 21 --epochs 12 $M > logs/G5_tcn192.log 2>&1 &
sleep 300; waitfree 9000
python train.py --name G5_tf --cell tf-k512-s512-h8 --layers 6 --hid 256 --lr 0.0005 --seed 22 --epochs 14 $M > logs/G5_tf.log 2>&1 &
sleep 300; waitfree 6000
python train.py --name G5_gru128 --layers 1 --hid 128 --seed 23 --epochs 8 $M > logs/G5_gru128.log 2>&1 &
wait
python ens_stack.py BG2_tcn192 BG3_tf BG5_tf384 BG6_tcn256 BG7_tf20 BG1_gru384 C3 C1 G5_tcn192 G5_tf G5_gru128 LR1_tcn30 > logs/round11_eval.log 2>&1
echo ROUND11_DONE >> logs/round11_eval.log
