#!/bin/bash
# Main box: evaluate the large-set recipe proxies once all are done: VAlx_s96 (main), VAlxrw_s96 + VAsx3_s96 (support), VAsxL_s96 (main) -> per-regime V2 vs VA_s96 / VAsx_s96 / VAkr_s96. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q LXP_DONE logs/queue_lxp.out 2>/dev/null && grep -q SXL_DONE logs/queue_sxl.out 2>/dev/null; do sleep 300; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LXRW_DONE /workspace/cx/logs/queue_lxrw.out && grep -q SX3_DONE /workspace/cx/logs/queue_sx3.out' < /dev/null 2>/dev/null; do sleep 300; done
for n in VAlxrw_s96 VAsx3_s96; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/$n.pt runs/ < /dev/null; done
python eval_mix.py VAlxrw_s96 VAsx3_s96 VAsxL_s96 > logs/lx2_eval.log 2>&1
python plots/regime_v2.py VA_s96 VAlx_s96 VAlxrw_s96 VAsx3_s96 VAsxL_s96 VAsx_s96 VAkr_s96 > logs/lx2_regime.log 2>&1; echo LXE_DONE
