#!/bin/bash
# Next self-distillation generation (teacher6 from the best teacher5 students and big models). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 20; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 40; done; }
until [ $(cat logs/G5_tcn256.log logs/G5_gru192.log | grep -c "^DONE\|Error") -ge 2 ]; do sleep 60; done
waitfree 7000
python teacher.py 6 G5_tcn192 G5_tcn256 G5_tf BG6_tcn256 BG2_tcn192 BG5_tf384 > logs/teacher6.log 2>&1
grep -q DONE logs/teacher6.log || { echo TEACHER_FAILED; exit 1; }
M="--maskw data/train_pm.npy --teacher data/train_tch6.npy --kd 30 --dist 1.0"
waitfree 9000; python train.py --name G6_tcn256 --cell tcn --layers 11 --hid 256 --lr 0.001 --seed 31 --epochs 14 $M > logs/G6_tcn256.log 2>&1 &
sleep 300; waitfree 9000; python train.py --name G6_tf --cell tf-k512-s512-h8 --layers 6 --hid 256 --lr 0.0005 --seed 32 --epochs 12 $M > logs/G6_tf.log 2>&1 &
sleep 300; waitfree 6000; python train.py --name G6_gru128 --layers 1 --hid 128 --seed 33 --epochs 8 $M > logs/G6_gru128.log 2>&1 &
wait
python ens_stack.py G6_tcn256 G6_tf G6_gru128 G5_tcn192 G5_tcn256 G5_tf BG6_tcn256 BG2_tcn192 BG5_tf384 > logs/round12_eval.log 2>&1
echo ROUND12_DONE >> logs/round12_eval.log
