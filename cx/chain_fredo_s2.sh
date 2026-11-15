#!/bin/bash
# 11-11 (s2): redo the F-steps of the best students with the better cross-fitted F-teachers shipped from main (valid_tchMQUF = E8ARTK.orig + [QE3M12 + QDFM12 : QE3WM12], valid_tchMQUBF = LTARTK.orig + same).
#  A side: students MA15S_s96 / MA25S_s197 (fourth round), F-teacher per regime MQVF = r0 rows from MQAF (RT85), r1-r3 rows from MQUF  -> MA15SV_s96, MA25SV_s197
#  B side: students MB15T_s96 / MB25T_s197 (fifth round, 16-epoch teacher), F-teacher MQUBF                                           -> MB15TV_s96, MB25TV_s197
#  Markers: logs/fredo.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/fredo.status; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
n=0; until [ -s /dev/shm/valid_tchMQUF.npy ] && [ -s /dev/shm/valid_tchMQUBF.npy ]; do sleep 30; n=$((n+1)); [ $n -gt 480 ] && fail timeout_teachers; done; sleep 20
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
$PY - > logs/mix_MQVF.log 2>&1 <<'PYEOF'
import numpy as np
D = '/workspace/cx/data/'; S = '/dev/shm/'; UN = np.array([.125, .241, .469, .657])
r = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); a = np.load(S + 'valid_tchMQAF.npy', mmap_mode='r'); b = np.load(S + 'valid_tchMQUF.npy', mmap_mode='r'); assert a.shape == b.shape
o = np.lib.format.open_memmap(S + 'valid_tchMQVF.npy', mode='w+', dtype=np.float16, shape=a.shape)
for i in range(0, len(r), 256):
    j = slice(i, i + 256); x = np.array(b[j]); m = r[j] == 0; x[m] = np.asarray(a[j])[m]; o[j] = x
o.flush(); print('MQVF r0 from MQAF', int((r == 0).sum()), 'others from MQUF'); print('MQVF_DONE')
PYEOF
grep -q MQVF_DONE logs/mix_MQVF.log || fail MQVF
ln -sf /dev/shm/train_tchMQS.npy /dev/shm/train_tchMQVF.npy; ln -sf /dev/shm/train_tchMQ3PB.npy /dev/shm/train_tchMQUBF.npy
for f in train_tchMQVF train_tchMQUBF; do [ -s /dev/shm/$f.npy ] || fail file_$f; done
for n in MA15S_s96 MA25S_s197 MB15T_s96 MB25T_s197; do [ -f runs/${n}_last.pt ] || fail missing_$n; done
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
fstep() {    # fstep OUT QTD TEACHER "head flags" INIT
  CX_QTD=$2 $PY train.py --name $1 $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${5}_last.pt > logs/$1.log 2>&1 || CX_QTD=$2 $PY train.py --name $1 $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${5}_last.pt > logs/$1.log 2>&1 || fail $1; }
fstep MA15SV_s96 1 MQVF "--tick 3 --nb 15" MA15S_s96; fstep MA25SV_s197 1 MQVF "--tick 1 --nb 25" MA25S_s197
fstep MB15TV_s96 0 MQUBF "--sx 256,2048 --tick 3 --nb 15" MB15T_s96; fstep MB25TV_s197 0 MQUBF "--sx 256,2048 --tick 1 --nb 25" MB25T_s197
echo "FREDO_DONE $(date -u +%H:%M)" >> $ST
