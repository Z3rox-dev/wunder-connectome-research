#!/bin/bash
# Main box: evaluate REC3 (main) + REC4 (support) recency-proxy runs vs VA_s96 / VA_s197 / T12H twins on V2 + holdout. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q REC3_DONE logs/queue_rec3.out 2>/dev/null; do sleep 300; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q REC4_DONE /workspace/cx/logs/queue_rec4.out' 2>/dev/null; do sleep 300; done
for n in VAk60_s300 VAN_s96 VAk10_s96 VAk60_s96; do [ -f runs/$n.pt ] || scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/; done
python eval_mix.py VAk100_s96 VAk60_s197 VAk60_s300 VAN_s96 > logs/rec34_eval.log 2>&1
python paired_boot.py VA_s96 VAk100_s96 VAk60_s96 VAN_s96 > logs/rec34_boot1.log 2>&1
python paired_boot.py VA_s197 VAk60_s197 > logs/rec34_boot2.log 2>&1
python paired_boot.py T12H_s300 VAk60_s300 > logs/rec34_boot3.log 2>&1; echo REC34_DONE
