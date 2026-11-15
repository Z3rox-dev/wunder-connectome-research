#!/bin/bash
# Main box: after SUP24_DONE on support, copy T12HN_s197 and evaluate vs T12H_s197 (T12HN_s400 was stopped to free the GPU for BV3). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q SUP24_DONE /workspace/cx/logs/queue_sup24.out' 2>/dev/null; do sleep 600; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/T12HN_s197.pt runs/
python eval_mix.py T12HN_s197 T12H_s197 > logs/lit26_eval.log 2>&1
python paired_boot.py T12H_s197 T12HN_s197 > logs/lit26_boot1.log 2>&1; echo LIT26_DONE
