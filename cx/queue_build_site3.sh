#!/bin/bash
# Build site-search batch 3 packages RT22..RT25 (A = BV3GF_T12H pair; B = single-factor LX variant x4). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate
fetch() { until ssh -o ConnectTimeout=15 -p $1 root@$2 "grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 180; done; scp -q -P $1 root@$2:/workspace/cx/runs/$3_last.pt runs/ < /dev/null; }
build() { python make_csub6.py sub/$1 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/$2_s96_last.pt runs/$2_s197_last.pt runs/$2_s300_last.pt runs/$2_s400_last.pt > logs/${1,,}_build.log 2>&1
  ref311/bin/python check_submission.py sub/$1 300 > logs/check_$1_300.log 2>&1; cp sub/$1.zip /workspace/$3.zip; echo $1_DONE >> logs/queue_build_site.out; }
( for s in 96 197 300 400; do fetch 7774 142.115.153.129 LXLR07_s$s; done; build RT22 LXLR07 submission_RT22_RT2plus_B_lr07 ) &
( for s in 96 197 300 400; do fetch 15893 183.88.235.132 LXE16_s$s; done; build RT23 LXE16 submission_RT23_RT2plus_B_epochs16 ) &
( for s in 96 197 300 400; do fetch 35768 154.68.174.226 LXD2_s$s; done; build RT24 LXD2 submission_RT24_RT2plus_B_dist2 ) &
( until grep -q LXV2_DONE logs/queue_site.out 2>/dev/null; do sleep 180; done; build RT25 LXV2 submission_RT25_RT2plus_B_vrep2 ) &
wait
