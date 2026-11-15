#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
until grep -q LXV3_DONE logs/queue_lxv3.out 2>/dev/null; do sleep 300; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LXV3S_DONE /workspace/cx/logs/queue_lxv3s.out' < /dev/null 2>/dev/null; do sleep 300; done
for n in VAsxL3_s96 VAsxL3_s197; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/ < /dev/null; done
python eval_mix.py VAsxLL_s96 VAsxLL_s197 VAsxL3_s96 VAsxL3_s197 > logs/lxv3_eval.log 2>&1
python plots/regime_v2.py VA_s96 VAsxL_s96 VAsxLL_s96 VAsxL3_s96 > logs/lxv3_regime.log 2>&1; python plots/regime_v2.py VA_s197 VAsxL_s197 VAsxLL_s197 VAsxL3_s197 >> logs/lxv3_regime.log 2>&1; echo LXV3E_DONE
