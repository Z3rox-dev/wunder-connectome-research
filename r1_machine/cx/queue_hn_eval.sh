#!/bin/bash
# Main box: evaluate T12HN_s96 (narrow encoders) when it finishes on support. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q "DONE best" /workspace/cx/logs/T12HN_s96.log' 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/T12HN_s96.pt runs/
python eval_mix.py T12HN_s96 T12H_s96 > logs/hn_eval.log 2>&1; python paired_boot.py T12H_s96 T12HN_s96 > logs/hn_boot.log 2>&1; echo HN_DONE
