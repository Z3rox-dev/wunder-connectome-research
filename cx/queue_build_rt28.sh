#!/bin/bash
# RT28 = period-hedge large set: B = {LX_s96, LX_s197 (RT2's, train+valid x3), LXT_s96, LXT_s197 (train-only)}; A = BV3GF_T12H pair. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate
for s in 96 197; do until ssh -o ConnectTimeout=15 -p 15893 root@183.88.235.132 "grep -q 'DONE best' /workspace/cx/logs/LXT_s$s.log" < /dev/null 2>/dev/null; do sleep 180; done; scp -q -P 15893 root@183.88.235.132:/workspace/cx/runs/LXT_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT28 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LX_s96_last.pt runs/LX_s197_last.pt runs/LXT_s96_last.pt runs/LXT_s197_last.pt > logs/rt28_build.log 2>&1
ref311/bin/python check_submission.py sub/RT28 40 > logs/check_RT28_40.log 2>&1
cp sub/RT28.zip /workspace/submission_RT28_RT2plus_B_periodhedge_2LX_2trainonly.zip; echo RT28_DONE >> logs/queue_build_site.out
