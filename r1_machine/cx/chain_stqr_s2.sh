#!/bin/bash
# 11-11 (s2, after chain_stqn_s2.sh): honest student-level judge of the REGIME-SPECIFIC design.  Teacher TQ16 = 0.5 * E8IP + 0.5 * mean(QDFM16 x3) (16-epoch mirror members);
# per-regime teacher TQR = TQ0 on the r0 sequences (no mirror: r0 loses with it), TQ16 on r1/r2/r3.  Students STQR_s96/s197/s300 with the mirror on r1-r3 only.  Evaluation vs STQ0 x4 -> logs/stqr_eval.log.  Markers: logs/stqr.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stqr.status; echo "START $(date -u +%H:%M)" >> $ST
until grep -q "STQN_END\|TQN_FAIL" logs/stqn.status 2>/dev/null; do sleep 30; done
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd\|[e]val_inp3"; do sleep 20; done; sleep 5
$PY mix_qtd.py TQ16 E8IP QDFM16_s96,QDFM16_s197,QDFM16_s300 0.5 all /dev/shm > logs/mix_TQ16.log 2>&1; grep -q MIXQ_DONE logs/mix_TQ16.log || { echo "TQ16_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }
$PY - > logs/mix_TQR.log 2>&1 <<'PYEOF'
import numpy as np
D = '/workspace/cx/data/'; S = '/dev/shm/'; UN = np.array([.125, .241, .469, .657])
for t in ('train', 'valid'):
    r = np.argmin(np.abs(np.load(D + f'{t}_unit.npy')[:, None] - UN[None]), 1); a = np.load(S + f'{t}_tchTQ0.npy', mmap_mode='r'); b = np.load(S + f'{t}_tchTQ16.npy', mmap_mode='r')
    o = np.lib.format.open_memmap(S + f'{t}_tchTQR.npy', mode='w+', dtype=np.float16, shape=a.shape)
    for i in range(0, len(r), 256):
        j = slice(i, i + 256); x = np.array(b[j]); m = r[j] == 0; x[m] = np.asarray(a[j])[m]; o[j] = x
    o.flush(); print(t, 'sequences', len(r), 'r0 from TQ0:', int((r == 0).sum()))
print('TQR_DONE')
PYEOF
grep -q TQR_DONE logs/mix_TQR.log || { echo "TQR_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }; echo "MIX_DONE $(date -u +%H:%M)" >> $ST
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
run() { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE $(date -u +%H:%M)" >> $ST || { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE(retry) $(date -u +%H:%M)" >> $ST || echo "$1_FAIL $(date -u +%H:%M)" >> $ST; }; }
R13="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
run STQR_s96 TQR "$R13" 96 & sleep 60; run STQR_s197 TQR "$R13" 197 & sleep 60; run STQR_s300 TQR "$R13" 300 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
{ echo "=== STQR (r0: control teacher, no mirror; r1-r3: 16-epoch mirror members in the teacher + mirror in the student) vs STQ0"; CX_NOSAVEQ=1 $PY $E $(ls_ok STQ0_s96 STQ0_s197 STQ0_s300 STQ0_s400) $(ls_ok STQR_s96 STQR_s197 STQR_s300); } > logs/stqr_eval.log 2>&1
echo "STQR_END $(date -u +%H:%M)" >> $ST
