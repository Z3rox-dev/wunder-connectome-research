#!/bin/bash
# Build RT26 (B = LX + wd .001) and RT27 (B = LX + wd 0): weight-decay hill-climb after RT16 (wd .003) .66656 > RT2 (wd .01) .66644. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate
fetch() { until ssh -o ConnectTimeout=15 -p $1 root@$2 "grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 180; done; scp -q -P $1 root@$2:/workspace/cx/runs/$3_last.pt runs/ < /dev/null; }
build() { python make_csub6.py sub/$1 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/$2_s96_last.pt runs/$2_s197_last.pt runs/$2_s300_last.pt runs/$2_s400_last.pt > logs/${1,,}_build.log 2>&1
  ref311/bin/python check_submission.py sub/$1 300 > logs/check_$1_300.log 2>&1; cp sub/$1.zip /workspace/$3.zip; echo $1_DONE >> logs/queue_build_site.out; }
( for s in 96 197 300; do fetch 35768 154.68.174.226 LXWD1_s$s; done; fetch 15893 183.88.235.132 LXWD1_s400; build RT26 LXWD1 submission_RT26_RT2plus_B_wd0001 ) &
( for s in 96 197 300 400; do fetch 15893 183.88.235.132 LXWD0_s$s; done; build RT27 LXWD0 submission_RT27_RT2plus_B_wd0 ) &
wait
