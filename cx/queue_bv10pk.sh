#!/bin/bash
# Main box: package BV10 (T12H x3 on train + valid x10) once the support model is done; quick technical check (300 valid seqs; same kernel/arch as BV3). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q BV10M_DONE logs/queue_bv10.out 2>/dev/null; do sleep 60; done
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q BV10S_DONE /workspace/cx/logs/queue_bv10s.out' 2>/dev/null; do sleep 120; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/BV10_T12H_s400_last.pt runs/
until grep -q BV3FL_DONE logs/queue_bv3fl.out 2>/dev/null; do sleep 60; done
python make_csub5.py sub/BV10_t12h3 sub/U19_t10x3 runs/BV10_T12H_s96_last.pt runs/BV10_T12H_s197_last.pt runs/BV10_T12H_s400_last.pt > logs/bv10_build.log 2>&1
ref311/bin/python check_submission.py sub/BV10_t12h3 300 > logs/check_BV10_300.log 2>&1
cp sub/BV10_t12h3.zip /workspace/submission_BV10_ckernel_hier_t12x3_trainvalid_v10.zip; echo BV10PK_DONE
