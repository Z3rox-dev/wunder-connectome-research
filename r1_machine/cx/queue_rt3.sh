#!/bin/bash
# Main box: RT3 routed package = set A BV3GF_T12H_s96/s197 (record small-tick models) + set B LXL x4 (longer memory). 300-seq check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q LXLM_DONE logs/queue_lxl.out 2>/dev/null; do sleep 120; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LXLS_DONE /workspace/cx/logs/queue_lxls.out' < /dev/null 2>/dev/null; do sleep 300; done
for n in LXL_s300 LXL_s400; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/${n}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT3_A2_B4L --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXL_s96_last.pt runs/LXL_s197_last.pt runs/LXL_s300_last.pt runs/LXL_s400_last.pt > logs/rt3_build.log 2>&1
ref311/bin/python check_submission.py sub/RT3_A2_B4L 300 > logs/check_RT3_300.log 2>&1
cp sub/RT3_A2_B4L.zip /workspace/submission_RT3_routed_A2gen2_B4longermemory.zip; echo RT3_DONE
