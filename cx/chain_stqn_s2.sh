#!/bin/bash
# 11-10 (s2, after prod_n_s2.sh): honest student-level judge of the SECOND-ROUND recipe.  Teacher TQN = 0.5 * E8IP + 0.5 * mean(QDFM12 x3) (12-epoch mirror members, all regimes);
# students STQN_s96/s197/s300 with the mirror on ALL regimes; extra controls STQ0_s300/s400 (teacher TQ0, no mirror) and STQM_s300 (first-round recipe).  Evaluation -> logs/stqn_eval.log.  Markers: logs/stqn.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1 CX_QTD=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/stqn.status; echo "START $(date -u +%H:%M)" >> $ST
until grep -q "PROD_N_DONE\|_FAIL" logs/prod_n.status 2>/dev/null; do sleep 30; done
while ps -eo args | grep -q "[t]rain.py --name\|[m]ix_qtd"; do sleep 20; done; sleep 5
$PY mix_qtd.py TQN E8IP QDFM12_s96,QDFM12_s197,QDFM12_s300 0.5 all /dev/shm > logs/mix_TQN.log 2>&1; grep -q MIXQ_DONE logs/mix_TQN.log || { echo "TQN_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }; echo "MIX_DONE $(date -u +%H:%M)" >> $ST
K="--hid 192 --layers 2 --cell mingru-H192 --epochs 14 --bs 16 --nb 15 --chunk 1000 --lr 1e-3 --wd 0.01 --mse 0.1 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --addvalid v1 --vrep 3 --evals 2 --unmix 1 --hier 128 --sside 48 --kdreg 0.5,0.5,0.5,2 --dist 1.0 --fast 1 --graph 1 --compile 1"
run() { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE $(date -u +%H:%M)" >> $ST || { $PY train.py --name $1 $K $3 --teacher /dev/shm/train_tch$2.npy --seed $4 > logs/$1.log 2>&1 && echo "$1_DONE(retry) $(date -u +%H:%M)" >> $ST || echo "$1_FAIL $(date -u +%H:%M)" >> $ST; }; }
ALL="--mirror exact --pmirror 0.5"; R13="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
run STQN_s96 TQN "$ALL" 96 & sleep 60; run STQN_s197 TQN "$ALL" 197 & sleep 60; run STQ0_s300 TQ0 "" 300 & wait
run STQN_s300 TQN "$ALL" 300 & sleep 60; run STQM_s300 TQM "$R13" 300 & sleep 60; run STQ0_s400 TQ0 "" 400 & wait
E=/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/eval_inp3.py
ls_ok() { for n in "$@"; do [ -f runs/$n.pt ] && echo -n "$n,"; done | sed 's/,$//'; }
C=$(ls_ok STQ0_s96 STQ0_s197 STQ0_s300 STQ0_s400)
{ echo "=== STQN (second round: 12-epoch mirror members in the teacher, students mirrored on all regimes) vs STQ0"; CX_NOSAVEQ=1 $PY $E $C $(ls_ok STQN_s96 STQN_s197 STQN_s300); echo "=== STQM (first round: mirror r1-r3) vs STQ0"; CX_NOSAVEQ=1 $PY $E $C $(ls_ok STQM_s96 STQM_s197 STQM_s300); } > logs/stqn_eval.log 2>&1
echo "STQN_END $(date -u +%H:%M)" >> $ST
