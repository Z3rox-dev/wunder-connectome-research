#!/bin/bash
# waits for STE8LR training (main 96/197, s2 300/400), copies s2 ckpts, builds V2 caches, compares mixed vs same-family A pairs.
# Watchdog: FAIL marker, or no log progress for 40 min, or 4 h total -> stop waiting.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1
S2="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 -p 7774 root@142.115.153.129"
t0=$(date +%s)
stale() { local f=$1; [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 2400 ]; }
until grep -qx STE8LR_TRAIN_DONE_96 logs/queue_lab.out && $S2 'grep -qx STE8LR_TRAIN_DONE_300 /workspace/cx/logs/queue_lab.out' 2>/dev/null; do
  if grep -qx STE8LR_FAIL logs/queue_lab.out || $S2 'grep -qx STE8LR_FAIL /workspace/cx/logs/queue_lab.out' 2>/dev/null; then echo JUDGE_STE8LR_FAIL >> logs/queue_lab.out; exit 1; fi
  if [ $(( $(date +%s) - t0 )) -gt 14400 ]; then echo JUDGE_STE8LR_TIMEOUT >> logs/queue_lab.out; exit 1; fi
  for f in logs/STE8LR_s96.log logs/STE8LR_s197.log; do if stale $f && ! grep -qx STE8LR_TRAIN_DONE_96 logs/queue_lab.out; then echo JUDGE_STE8LR_STALL_$f >> logs/queue_lab.out; exit 1; fi; done
  sleep 120
done
for s in 300 400; do scp -q -P 7774 root@142.115.153.129:/workspace/cx/runs/STE8LR_s${s}_last.pt root@142.115.153.129:/workspace/cx/runs/STE8LR_s${s}.pt runs/ 2>/dev/null || scp -q -P 7774 "root@142.115.153.129:/workspace/cx/runs/STE8LR_s${s}*.pt" runs/; done
python eval_mix.py STE8_s96 STE8_s197 STE8_s300 STE8_s400 STE8LR_s96 STE8LR_s197 STE8LR_s300 STE8LR_s400 > logs/ste8lr_eval.log 2>&1
M="STE8_s96 STE8_s197 STE8_s300 STE8_s400"; L="STE8LR_s96 STE8LR_s197 STE8LR_s300 STE8LR_s400"; specs=""
for a in $M; do for b in $M; do [[ "$a" < "$b" ]] && specs="$specs $a+$b"; done; done
for a in $M; do for b in $L; do specs="$specs $a+$b"; done; done
for a in $L; do for b in $L; do [[ "$a" < "$b" ]] && specs="$specs $a+$b"; done; done
specs="$specs STE8_s96+STE8_s197+STE8_s300+STE8_s400 STE8_s96+STE8_s197+STE8LR_s96+STE8LR_s197 STE8LR_s96+STE8LR_s197+STE8LR_s300+STE8LR_s400"
python plots/v2abs.py $M $L > logs/ste8lr_v2.log 2>&1; python plots/v2ens.py $specs >> logs/ste8lr_v2.log 2>&1
echo JUDGE_STE8LR_DONE >> logs/queue_lab.out
