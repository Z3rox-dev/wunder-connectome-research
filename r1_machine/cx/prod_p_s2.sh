#!/bin/bash
# 11-11 THIRD ROUND (s2): the mirror only through the TEACHER, students WITHOUT the mirror (honest student judge STQT: V2 +.0012, r0 +.0006, r1 +.0009, r3 +.0032 with r3-without-c1 +.0037; no cell negative).
#   Teachers: A side MQR = per regime: r0 sequences from MQA (RT85 teacher, no mirror), r1/r2/r3 from MQN (E8A + 12-epoch mirror members LQN); B side MQNB (LTA + LQN).
#   F-step teachers (valid, cross-fitted): MQRF = r0 from MQAF, r1-r3 from MQMF;  MQNBF (= MQMBF).
#   Students (RT70a recipes, NO mirror): MA15P_s96, MA25P_s197 (CX_QTD=1), MB15P_s96, MB25P_s197 (CX_QTD=0, sx 256,2048); F-steps -> M?..PF_s*.   Markers: logs/prod_p.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_p.status; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
for f in train_tchMQA valid_tchMQA train_tchMQN valid_tchMQN valid_tchMQAF valid_tchMQMF train_tchMQNB valid_tchMQNB valid_tchMQMBF; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
$PY - > logs/mix_MQR.log 2>&1 <<'PYEOF'
import numpy as np
D = '/workspace/cx/data/'; S = '/dev/shm/'; UN = np.array([.125, .241, .469, .657])
def build(t, a_name, b_name, out):
    r = np.argmin(np.abs(np.load(D + f'{t}_unit.npy')[:, None] - UN[None]), 1); a = np.load(S + f'{t}_tch{a_name}.npy', mmap_mode='r'); b = np.load(S + f'{t}_tch{b_name}.npy', mmap_mode='r'); assert a.shape == b.shape == (len(r), a.shape[1], 2)
    o = np.lib.format.open_memmap(S + f'{t}_tch{out}.npy', mode='w+', dtype=np.float16, shape=a.shape)
    for i in range(0, len(r), 256):
        j = slice(i, i + 256); x = np.array(b[j]); m = r[j] == 0; x[m] = np.asarray(a[j])[m]; o[j] = x
    o.flush(); print(t, out, 'sequences', len(r), 'r0 from', a_name, int((r == 0).sum()), 'others from', b_name)
build('train', 'MQA', 'MQN', 'MQR'); build('valid', 'MQA', 'MQN', 'MQR'); build('valid', 'MQAF', 'MQMF', 'MQRF'); print('MQR_DONE')
PYEOF
grep -q MQR_DONE logs/mix_MQR.log || fail MQR; ln -sf /dev/shm/train_tchMQR.npy /dev/shm/train_tchMQRF.npy; ln -sf /dev/shm/train_tchMQNB.npy /dev/shm/train_tchMQPBF.npy; ln -sf /dev/shm/valid_tchMQMBF.npy /dev/shm/valid_tchMQPBF.npy; echo "TEACHERS_DONE $(date -u +%H:%M)" >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
stu() {      # stu NAME QTD TEACHER SEED "head flags"   (one automatic retry)
  CX_QTD=$2 $PY train.py --name $1 $M --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1 || { echo "RETRY $1 $(date -u +%H:%M)" >> $ST; CX_QTD=$2 $PY train.py --name $1 $M --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1; }; }
fstep() {    # fstep NAME QTD TEACHER "head flags"
  CX_QTD=$2 $PY train.py --name ${1/P_/PF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/P_/PF_}.log 2>&1 || CX_QTD=$2 $PY train.py --name ${1/P_/PF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/P_/PF_}.log 2>&1 || fail ${1/P_/PF_}; }
T0=$(date +%s)
stu MA15P_s96 1 MQR 96 "--tick 3 --nb 15" & sleep 60; stu MA25P_s197 1 MQR 197 "--tick 1 --nb 25" & sleep 60; stu MB15P_s96 0 MQNB 96 "--sx 256,2048 --tick 3 --nb 15" & wait
for n in MA15P_s96 MA25P_s197 MB15P_s96; do [ -f runs/${n}_last.pt ] && [ $(stat -c %Y runs/${n}_last.pt) -ge $T0 ] || fail $n; done; echo "STUDENTS1_DONE $(date -u +%H:%M)" >> $ST
stu MB25P_s197 0 MQNB 197 "--sx 256,2048 --tick 1 --nb 25" & sleep 60
fstep MA15P_s96 1 MQRF "--tick 3 --nb 15"; fstep MA25P_s197 1 MQRF "--tick 1 --nb 25"; fstep MB15P_s96 0 MQPBF "--sx 256,2048 --tick 3 --nb 15"; echo "F1_DONE $(date -u +%H:%M)" >> $ST
wait
[ -f runs/MB25P_s197_last.pt ] && [ $(stat -c %Y runs/MB25P_s197_last.pt) -ge $T0 ] || fail MB25P_s197; echo "STUDENTS2_DONE $(date -u +%H:%M)" >> $ST
fstep MB25P_s197 0 MQPBF "--sx 256,2048 --tick 1 --nb 25"
echo "PROD_P_DONE $(date -u +%H:%M)" >> $ST
