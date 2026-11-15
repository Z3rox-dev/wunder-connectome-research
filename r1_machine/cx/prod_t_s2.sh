#!/bin/bash
# 11-11 FIFTH ROUND (s2): as the third/fourth round (mirror only through the teacher, students without the mirror) but teacher members with 16 EPOCHS
# (LQ3P s96/197/300 = CX_QTD=3 + mirror; LQP s96/197 = CX_QTD=1 + mirror): the 16 epochs move the r3 gain outside c1 (student judge STQT: r3 without c1 +.0037, c1 +.0019).
#  Teachers: MQ3P = 0.5 * E8A + 0.5 * mean(members) ; MQ3PB = 0.5 * LTA + 0.5 * mean(members); A per-regime MQT = r0 from MQA (RT85 teacher), r1-r3 from MQ3P.
#  Students: MA15T_s96, MA25T_s197 (CX_QTD=1), MB15T_s96, MB25T_s197 (CX_QTD=0, sx); F-steps (MQRF / MQMBF) -> M?..TF_s*.   Markers: logs/prod_t.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_t.status; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
MEM=$(ls_ok LQ3P_s96 LQ3P_s197 LQ3P_s300 LQP_s96 LQP_s197); [ $(echo $MEM | tr ',' ' ' | wc -w) -ge 4 ] || fail members
CX_QTD=3 $PY mix_qtd.py MQ3P E8A $MEM 0.5 all /dev/shm > logs/mix_MQ3P.log 2>&1 &
P1=$!; sleep 20
CX_QTD=3 $PY mix_qtd.py MQ3PB LTA $MEM 0.5 all /dev/shm > logs/mix_MQ3PB.log 2>&1 &
P2=$!; wait $P1; wait $P2; grep -q MIXQ_DONE logs/mix_MQ3P.log || fail MQ3P; grep -q MIXQ_DONE logs/mix_MQ3PB.log || fail MQ3PB
$PY - > logs/mix_MQT.log 2>&1 <<'PYEOF'
import numpy as np
D = '/workspace/cx/data/'; S = '/dev/shm/'; UN = np.array([.125, .241, .469, .657])
for t in ('train', 'valid'):
    r = np.argmin(np.abs(np.load(D + f'{t}_unit.npy')[:, None] - UN[None]), 1); a = np.load(S + f'{t}_tchMQA.npy', mmap_mode='r'); b = np.load(S + f'{t}_tchMQ3P.npy', mmap_mode='r'); assert a.shape == b.shape
    o = np.lib.format.open_memmap(S + f'{t}_tchMQT.npy', mode='w+', dtype=np.float16, shape=a.shape)
    for i in range(0, len(r), 256):
        j = slice(i, i + 256); x = np.array(b[j]); m = r[j] == 0; x[m] = np.asarray(a[j])[m]; o[j] = x
    o.flush(); print(t, 'MQT r0 from MQA', int((r == 0).sum()), 'others from MQ3P')
print('MQT_DONE')
PYEOF
grep -q MQT_DONE logs/mix_MQT.log || fail MQT
ln -sf /dev/shm/train_tchMQT.npy /dev/shm/train_tchMQTF.npy; ln -sf /dev/shm/valid_tchMQRF.npy /dev/shm/valid_tchMQTF.npy; ln -sf /dev/shm/train_tchMQ3PB.npy /dev/shm/train_tchMQ3PBF.npy; ln -sf /dev/shm/valid_tchMQMBF.npy /dev/shm/valid_tchMQ3PBF.npy
for f in valid_tchMQTF valid_tchMQ3PBF train_tchMQT train_tchMQ3PB; do [ -s /dev/shm/$f.npy ] || fail file_$f; done; echo "MIX_DONE $MEM $(date -u +%H:%M)" >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
stu() { CX_QTD=$2 $PY train.py --name $1 $M --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1 || { echo "RETRY $1 $(date -u +%H:%M)" >> $ST; CX_QTD=$2 $PY train.py --name $1 $M --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1; }; }
fstep() { CX_QTD=$2 $PY train.py --name ${1/T_/TF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/T_/TF_}.log 2>&1 || CX_QTD=$2 $PY train.py --name ${1/T_/TF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/T_/TF_}.log 2>&1 || fail ${1/T_/TF_}; }
T1=$(date +%s)
stu MB15T_s96 0 MQ3PB 96 "--sx 256,2048 --tick 3 --nb 15" & sleep 60; stu MB25T_s197 0 MQ3PB 197 "--sx 256,2048 --tick 1 --nb 25" & sleep 60; stu MA15T_s96 1 MQT 96 "--tick 3 --nb 15" & wait
for n in MB15T_s96 MB25T_s197 MA15T_s96; do [ -f runs/${n}_last.pt ] && [ $(stat -c %Y runs/${n}_last.pt) -ge $T1 ] || fail $n; done; echo "STUDENTS1_DONE $(date -u +%H:%M)" >> $ST
stu MA25T_s197 1 MQT 197 "--tick 1 --nb 25" & sleep 60
fstep MB15T_s96 0 MQ3PBF "--sx 256,2048 --tick 3 --nb 15"; fstep MB25T_s197 0 MQ3PBF "--sx 256,2048 --tick 1 --nb 25"; fstep MA15T_s96 1 MQTF "--tick 3 --nb 15"; echo "F1_DONE $(date -u +%H:%M)" >> $ST
wait
[ -f runs/MA25T_s197_last.pt ] && [ $(stat -c %Y runs/MA25T_s197_last.pt) -ge $T1 ] || fail MA25T_s197; echo "STUDENTS2_DONE $(date -u +%H:%M)" >> $ST
fstep MA25T_s197 1 MQTF "--tick 1 --nb 25"
echo "PROD_T_DONE $(date -u +%H:%M)" >> $ST
