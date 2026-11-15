#!/bin/bash
# Build the site-search packages RT14..RT17 (A = BV3GF_T12H_s96/s197 as RT2; B = single-factor LX variant x4, seeds 96/197/300/400). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate
fetch() { # PORT HOST NAME
  until ssh -o ConnectTimeout=15 -p $1 root@$2 "grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 120; done
  scp -q -P $1 root@$2:/workspace/cx/runs/$3_last.pt runs/ < /dev/null
}
build() { # TAG NAME ZIPNAME
  python make_csub6.py sub/$1 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/$2_s96_last.pt runs/$2_s197_last.pt runs/$2_s300_last.pt runs/$2_s400_last.pt > logs/${1,,}_build.log 2>&1
  ref311/bin/python check_submission.py sub/$1 300 > logs/check_$1_300.log 2>&1
  cp sub/$1.zip /workspace/$3.zip; echo $1_DONE >> logs/queue_build_site.out
}
( for s in 96 197 300 400; do fetch 7774 142.115.153.129 LXH160_s$s; done; build RT14 LXH160 submission_RT14_RT2plus_B_hier160 ) &
( for s in 96 197 300 400; do fetch 15893 183.88.235.132 LXM2_s$s; done; build RT15 LXM2 submission_RT15_RT2plus_B_mse02 ) &
( for s in 96 197 300 400; do fetch 35768 154.68.174.226 LXWD3_s$s; done; build RT16 LXWD3 submission_RT16_RT2plus_B_wd0003 ) &
( until grep -q LXK15_DONE logs/queue_site.out 2>/dev/null; do sleep 120; done; build RT17 LXK15 submission_RT17_RT2plus_B_largeKD45 ) &
wait
