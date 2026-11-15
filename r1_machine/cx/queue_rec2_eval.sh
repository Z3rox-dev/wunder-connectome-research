#!/bin/bash
# Main box: evaluate the support proxy runs: VA_s197/VB_s197 (after VKD2_DONE) and VAk10_s96/VAk60_s96 (after REC2_DONE), judged on V2 + holdout. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q VKD2_DONE /workspace/cx/logs/queue_vkd2.out' 2>/dev/null; do sleep 600; done
for n in VA_s197 VB_s197; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/; done
python eval_mix.py VA_s197 VB_s197 T12H_s197 > logs/vkd2_eval.log 2>&1; python paired_boot.py T12H_s197 VA_s197 VB_s197 > logs/vkd2_boot.log 2>&1; echo VKD2E_DONE
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q REC2_DONE /workspace/cx/logs/queue_rec2.out' 2>/dev/null; do sleep 600; done
for n in VAk10_s96 VAk60_s96; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/; done
python eval_mix.py VAk10_s96 VAk60_s96 VA_s96 > logs/rec2_eval.log 2>&1; python paired_boot.py VA_s96 VAk10_s96 VAk60_s96 > logs/rec2_boot.log 2>&1; echo REC2E_DONE
