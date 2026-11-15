#!/bin/bash
# 11-11 FOURTH ROUND (s2): teacher members with BOTH member-level levers (front-end CX_QTD=3 = exact decode + old-unmix levels; mirror, 12 epochs), students unchanged (no mirror, CX_QTD=1 / old front-end).
#  Part 1 (honest student judge STQU): TQ3F = E8IP + QE3F x3 (r0 rows), TQ3M = E8IP + QE3M12 x3 (r1-r3 rows) -> per-regime teacher TQU -> students STQU_s96/197/300 (no mirror) -> logs/stqu_eval.log
#  Part 2 (production): LQ3M s400/500/600 here; LQ3M s96/197/300 and LQ3 s96/197/300 (no mirror, for r0) from main -> teachers MQ3F (E8A + LQ3), MQ3M (E8A + LQ3M), MQ3B (LTA + LQ3M)
#          -> per-regime A teacher MQS (r0 from MQ3F, r1-r3 from MQ3M) -> students MA15S_s96, MA25S_s197 (CX_QTD=1), MB15S_s96, MB25S_s197 (CX_QTD=0, sx) -> F-steps (MQRF / MQMBF) -> M?..SF_s*.
#  Markers: logs/prod_s.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/prod_s.status; echo "START $(date -u +%H:%M)" >> $ST
fail() { echo "$1_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
regmix() {      # regmix TAGS A B OUT  : per-regime teacher, r0 sequences from A, the others from B, for each tag in TAGS ("train valid" or "valid")
  $PY - "$@" <<'PYEOF'
import numpy as np, sys
tags, A, B, OUT = sys.argv[1].split(), sys.argv[2], sys.argv[3], sys.argv[4]; D = '/workspace/cx/data/'; S = '/dev/shm/'; UN = np.array([.125, .241, .469, .657])
for t in tags:
    r = np.argmin(np.abs(np.load(D + f'{t}_unit.npy')[:, None] - UN[None]), 1); a = np.load(S + f'{t}_tch{A}.npy', mmap_mode='r'); b = np.load(S + f'{t}_tch{B}.npy', mmap_mode='r'); assert a.shape == b.shape
    o = np.lib.format.open_memmap(S + f'{t}_tch{OUT}.npy', mode='w+', dtype=np.float16, shape=a.shape)
    for i in range(0, len(r), 256):
        j = slice(i, i + 256); x = np.array(b[j]); m = r[j] == 0; x[m] = np.asarray(a[j])[m]; o[j] = x
    o.flush(); print(t, OUT, 'r0 from', A, int((r == 0).sum()), 'others from', B)
print('REGMIX_DONE', OUT)
PYEOF
}
# ---------- part 1: honest student judge ----------
CX_QTD=3 $PY mix_qtd.py TQ3F E8IP QE3F_s96,QE3F_s197,QE3F_s300 0.5 all /dev/shm > logs/mix_TQ3F.log 2>&1 &
P1=$!; sleep 20
CX_QTD=3 $PY mix_qtd.py TQ3M E8IP QE3M12_s96,QE3M12_s197,QE3M12_s300 0.5 all /dev/shm > logs/mix_TQ3M.log 2>&1 &
P2=$!; wait $P1; wait $P2; grep -q MIXQ_DONE logs/mix_TQ3F.log || fail TQ3F; grep -q MIXQ_DONE logs/mix_TQ3M.log || fail TQ3M
regmix "train valid" TQ3F TQ3M TQU > logs/mix_TQU.log 2>&1; grep -q "REGMIX_DONE TQU" logs/mix_TQU.log || fail TQU; echo "JUDGE_TEACHERS_DONE $(date -u +%H:%M)" >> $ST
KJ="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
jrun() { CX_QTD=1 $PY train.py --name $1 $KJ --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1 || CX_QTD=1 $PY train.py --name $1 $KJ --teacher /dev/shm/train_tchTQU.npy --seed $2 > logs/$1.log 2>&1; }
jrun STQU_s96 96 & sleep 60; jrun STQU_s197 197 & sleep 60; jrun STQU_s300 300 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
{ echo "=== STQU (no mirror in the student; teacher members with CX_QTD=3: r0 from QE3F, r1-r3 from QE3M12) vs STQ0   [STQT: V2 +.0012, r0 +.0007, r1 +.0010, r2 +.0004, r3 +.0032, r3noc1 +.0036]"; CX_NOSAVEQ=1 CX_QTD=1 $PY $E $(ls_ok STQ0_s96 STQ0_s197 STQ0_s300 STQ0_s400) $(ls_ok STQU_s96 STQU_s197 STQU_s300); } > logs/stqu_eval.log 2>&1
echo "JUDGE_DONE $(date -u +%H:%M)" >> $ST
# ---------- part 2: production ----------
K="--addvalid all --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 12 --maskw data/train_pm.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --hier 128 --dist 1.0 --fast 1 --graph 1 --evals 4"
mem() { CX_QTD=3 $PY train.py --name LQ3M_s$1 $K --mirror exact --pmirror 0.5 --seed $1 > logs/LQ3M_s$1.log 2>&1; }
T0=$(date +%s)
for s in 400 500 600; do mem $s & sleep 45; done; wait
for s in 400 500 600; do [ -f runs/LQ3M_s$s.pt ] && [ $(stat -c %Y runs/LQ3M_s$s.pt) -ge $T0 ] || { echo "RETRY LQ3M_s$s $(date -u +%H:%M)" >> $ST; mem $s; }; done
echo "MEMBERS_LOCAL_DONE $(ls runs/LQ3M_s400.pt runs/LQ3M_s500.pt runs/LQ3M_s600.pt 2>/dev/null | wc -l) $(date -u +%H:%M)" >> $ST
n=0; until [ $(ls runs/LQ3M_s96.pt runs/LQ3M_s197.pt runs/LQ3M_s300.pt runs/LQ3_s96.pt runs/LQ3_s197.pt runs/LQ3_s300.pt 2>/dev/null | wc -l) -ge 6 ] || [ -f logs/prod_s.go ]; do sleep 20; n=$((n+1)); [ $n -gt 180 ] && break; done; sleep 15
MEMM=$(ls_ok LQ3M_s96 LQ3M_s197 LQ3M_s300 LQ3M_s400 LQ3M_s500 LQ3M_s600); MEMF=$(ls_ok LQ3_s96 LQ3_s197 LQ3_s300)
[ $(echo $MEMM | tr ',' ' ' | wc -w) -ge 4 ] || fail members_mirror; [ $(echo $MEMF | tr ',' ' ' | wc -w) -ge 2 ] || fail members_r0
CX_QTD=3 $PY mix_qtd.py MQ3F E8A $MEMF 0.5 all /dev/shm > logs/mix_MQ3F.log 2>&1 &
P1=$!; sleep 20
CX_QTD=3 $PY mix_qtd.py MQ3M E8A $MEMM 0.5 all /dev/shm > logs/mix_MQ3M.log 2>&1 &
P2=$!; sleep 20
CX_QTD=3 $PY mix_qtd.py MQ3B LTA $MEMM 0.5 all /dev/shm > logs/mix_MQ3B.log 2>&1 &
P3=$!; wait $P1; wait $P2; wait $P3
for m in MQ3F MQ3M MQ3B; do grep -q MIXQ_DONE logs/mix_$m.log || fail $m; done
regmix "train valid" MQ3F MQ3M MQS > logs/mix_MQS.log 2>&1; grep -q "REGMIX_DONE MQS" logs/mix_MQS.log || fail MQS
ln -sf /dev/shm/train_tchMQS.npy /dev/shm/train_tchMQSF.npy; ln -sf /dev/shm/valid_tchMQRF.npy /dev/shm/valid_tchMQSF.npy; ln -sf /dev/shm/train_tchMQ3B.npy /dev/shm/train_tchMQ3BF.npy; ln -sf /dev/shm/valid_tchMQMBF.npy /dev/shm/valid_tchMQ3BF.npy
for f in valid_tchMQSF valid_tchMQ3BF train_tchMQS train_tchMQ3B; do [ -s /dev/shm/$f.npy ] || fail file_$f; done; echo "MIX_DONE $MEMM | $MEMF $(date -u +%H:%M)" >> $ST
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"
stu() { CX_QTD=$2 $PY train.py --name $1 $M --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1 || { echo "RETRY $1 $(date -u +%H:%M)" >> $ST; CX_QTD=$2 $PY train.py --name $1 $M --teacher /dev/shm/train_tch$3.npy $5 --seed $4 > logs/$1.log 2>&1; }; }
fstep() { CX_QTD=$2 $PY train.py --name ${1/S_/SF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/S_/SF_}.log 2>&1 || CX_QTD=$2 $PY train.py --name ${1/S_/SF_} $F --teacher /dev/shm/train_tch$3.npy $4 --init runs/${1}_last.pt > logs/${1/S_/SF_}.log 2>&1 || fail ${1/S_/SF_}; }
T1=$(date +%s)
stu MA15S_s96 1 MQS 96 "--tick 3 --nb 15" & sleep 60; stu MA25S_s197 1 MQS 197 "--tick 1 --nb 25" & sleep 60; stu MB15S_s96 0 MQ3B 96 "--sx 256,2048 --tick 3 --nb 15" & wait
for n in MA15S_s96 MA25S_s197 MB15S_s96; do [ -f runs/${n}_last.pt ] && [ $(stat -c %Y runs/${n}_last.pt) -ge $T1 ] || fail $n; done; echo "STUDENTS1_DONE $(date -u +%H:%M)" >> $ST
stu MB25S_s197 0 MQ3B 197 "--sx 256,2048 --tick 1 --nb 25" & sleep 60
fstep MA15S_s96 1 MQSF "--tick 3 --nb 15"; fstep MA25S_s197 1 MQSF "--tick 1 --nb 25"; fstep MB15S_s96 0 MQ3BF "--sx 256,2048 --tick 3 --nb 15"; echo "F1_DONE $(date -u +%H:%M)" >> $ST
wait
[ -f runs/MB25S_s197_last.pt ] && [ $(stat -c %Y runs/MB25S_s197_last.pt) -ge $T1 ] || fail MB25S_s197; echo "STUDENTS2_DONE $(date -u +%H:%M)" >> $ST
fstep MB25S_s197 0 MQ3BF "--sx 256,2048 --tick 1 --nb 25"
echo "PROD_S_DONE $(date -u +%H:%M)" >> $ST
