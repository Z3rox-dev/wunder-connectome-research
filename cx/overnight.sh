#!/bin/bash
# Overnight pipeline (2026-10-14/15). Launch with setsid. Never stops the machine.
# 1) B-version of the 2-layer GRU (site candidate)  2) teacher7 from the strongest big models once G6_tcn384 is done
# 3) teacher7 students: TCN-256 (record), GRU 2x192 and GRU-256 (deployable)  4) evaluation table.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
done_log() { grep -q "^DONE\|Error" "logs/$1.log" 2>/dev/null; }
T5="--maskw data/train_pm.npy --teacher data/train_tch5.npy --kd 30 --dist 1.0"
waitfree 7000; python train.py --name G5_gru2x192_full --addvalid all --layers 2 --hid 192 --seed 30 --epochs 8 $T5 > logs/G5_gru2x192_full.log 2>&1 &
until done_log G6_tcn384; do sleep 120; done
waitfree 7000; python teacher.py 7 G6_tcn384 G6_tcn256 G5_tcn384r BG5_tf384 G5_tf BG6_tcn256 > logs/teacher7.log 2>&1
grep -q DONE logs/teacher7.log || { echo TEACHER7_FAILED; exit 1; }
T7="--maskw data/train_pm.npy --teacher data/train_tch7.npy --kd 30 --dist 1.0"
waitfree 9000; python train.py --name G7_tcn256 --cell tcn --layers 11 --hid 256 --lr 0.001 --seed 41 --epochs 14 $T7 > logs/G7_tcn256.log 2>&1 &
sleep 400; waitfree 7000; python train.py --name G7_gru2x192 --layers 2 --hid 192 --seed 42 --epochs 8 $T7 > logs/G7_gru2x192.log 2>&1 &
sleep 400; waitfree 6500; python train.py --name G7_gru256 --layers 1 --hid 256 --seed 43 --epochs 8 $T7 > logs/G7_gru256.log 2>&1 &
wait
python ens_stack.py G7_tcn256 G7_gru2x192 G7_gru256 G6_tcn384 G6_tcn256 G5_tcn384r BG5_tf384 G5_tf BG6_tcn256 G5_gru2x192 G5_gru256 > logs/overnight_eval.log 2>&1
echo OVERNIGHT_DONE >> logs/overnight_eval.log
