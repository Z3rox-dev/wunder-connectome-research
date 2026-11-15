#!/bin/bash
# Main box: build the first REGIME-ROUTED package RT1: set A (small ticks) = BV3KF_s96 + BV3KF_s197 (2 models), set B (large tick) = LX_s96/s197/s300/s400 (4 models, sx + kdreg). 300-seq technical check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q LX2_DONE logs/queue_lx2.out 2>/dev/null; do sleep 120; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LXS_DONE /workspace/cx/logs/queue_lxs.out' < /dev/null 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/LX_s400_last.pt runs/ < /dev/null
python make_csub6.py sub/RT1_A2_B4 --a runs/BV3KF_s96_last.pt runs/BV3KF_s197_last.pt --b runs/LX_s96_last.pt runs/LX_s197_last.pt runs/LX_s300_last.pt runs/LX_s400_last.pt > logs/rt1_build.log 2>&1
ref311/bin/python check_submission.py sub/RT1_A2_B4 300 > logs/check_RT1_300.log 2>&1
cp sub/RT1_A2_B4.zip /workspace/submission_RT1_routed_A2kdreg_B4longmemory.zip; echo RT1_DONE
