#!/bin/bash
# Main box: evaluate VAkr_s96 (per-regime KD) vs VA_s96 on V2 overall / small / large + paired bootstrap. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q KR1_DONE /workspace/cx/logs/queue_kr1.out' < /dev/null 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/VAkr_s96.pt runs/ < /dev/null
python eval_mix.py VAkr_s96 > logs/kr_eval.log 2>&1; python paired_boot.py VA_s96 VAkr_s96 > logs/kr_boot.log 2>&1
python plots/regime_v2.py VA_s96 VAkr_s96 VAk60_s96 VAk10_s96 > logs/kr_regime.log 2>&1; echo KRE_DONE
