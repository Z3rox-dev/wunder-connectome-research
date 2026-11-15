#!/bin/bash
# Main box: after SUP23_DONE on support, copy the lr replicas (seed 197) and evaluate vs T12H_s197. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q SUP23_DONE /workspace/cx/logs/queue_sup23.out' 2>/dev/null; do sleep 600; done
for n in T12H_lr07_s197 T12H_lr14_s197; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/; done
python eval_mix.py T12H_lr07_s197 T12H_lr14_s197 T12H_s197 > logs/lr197_eval.log 2>&1
python paired_boot.py T12H_s197 T12H_lr07_s197 T12H_lr14_s197 > logs/lr197_boot.log 2>&1; echo LR197_DONE
