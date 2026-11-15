#!/bin/bash
# LRU teacher-diversity judge (main): waits LRU_DONE (s2), fetches LE8LRU s96/s197, caches, then teacher-level V2 (r3) of E8 (+2 LRU | +2 TCN).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1
until timeout 40 ssh -p 7774 -o StrictHostKeyChecking=no -o ConnectTimeout=15 root@142.115.153.129 'grep -qx LRU_DONE /workspace/cx/logs/queue_lab.out' 2>/dev/null; do sleep 60; done
for s in 96 197; do scp -q -P 7774 -o StrictHostKeyChecking=no root@142.115.153.129:/workspace/cx/runs/LE8LRU_s$s.pt runs/ < /dev/null; done
python eval_mix.py LE8LRU_s96 LE8LRU_s197 > logs/lru_eval.log 2>&1
E8=LE8F_s96+LE8F_s197+LE8F_s300+LE8F_s400+LE8F_s500+LE8F_s600
{ python plots/v2abs.py LE8LRU_s96 LE8LRU_s197 LE8TCN_s96 LE8TCN_s197; python plots/v2ens.py $E8 $E8+LE8LRU_s96+LE8LRU_s197 $E8+LE8TCN_s96+LE8TCN_s197 $E8+LE8TCN_s96+LE8TCN_s197+LE8LRU_s96+LE8LRU_s197; } > logs/lru_div.log 2>&1
echo LRUDIV_DONE >> logs/queue_lab.out
