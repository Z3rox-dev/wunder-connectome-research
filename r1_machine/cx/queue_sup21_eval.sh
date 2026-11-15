#!/bin/bash
# Main box: after SUP21_DONE on support, copy T12H_E28_s197 + T12HW_s96 checkpoints and evaluate vs their twins. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q SUP21_DONE /workspace/cx/logs/queue_sup21.out' 2>/dev/null; do sleep 600; done
for n in T12H_E28_s197 T12HW_s96; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/; done
python eval_mix.py T12H_E28_s197 T12H_s197 T12HW_s96 T12H_s96 > logs/sup21_eval.log 2>&1
python paired_boot.py T12H_s197 T12H_E28_s197 > logs/sup21_boot1.log 2>&1; python paired_boot.py T12H_s96 T12HW_s96 > logs/sup21_boot2.log 2>&1; echo SUP21E_DONE
