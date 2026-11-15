#!/bin/bash
# Main box: per-regime V2 of the large-set replicas (seeds 96 + 197). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q LXR_DONE logs/queue_lxr.out 2>/dev/null; do sleep 300; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LXR2_DONE /workspace/cx/logs/queue_lxr2.out' < /dev/null 2>/dev/null; do sleep 300; done
for n in VAsxLk_s96 VAsxLk_s197; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/ < /dev/null; done
python eval_mix.py VAsxL_s197 VAlx_s197 VAsxLk_s96 VAsxLk_s197 > logs/lxr_eval.log 2>&1
python plots/regime_v2.py VA_s96 VAsxLk_s96 VAsxL_s96 VAlx_s96 VAsx_s96 > logs/lxr_regime.log 2>&1
python plots/regime_v2.py VA_s197 VAsxLk_s197 VAsxL_s197 VAlx_s197 VAsx_s197 VAkr_s197 >> logs/lxr_regime.log 2>&1; echo LXRE_DONE
