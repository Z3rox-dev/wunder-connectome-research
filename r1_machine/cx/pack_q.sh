#!/bin/bash
# 11-10: build the RT85 family (A side = students with the exact volume decode, B side = RT80's; kernel mgu16x_q9.c via handoff/build_rt85.py).
# Usage: pack_q.sh TAG "A specs"      e.g.  pack_q.sh RT85_qtdA_int8 "runs/MA15QF_s96.pt:0.65,0.5,0.4 runs/MA25QF_s197.pt:0.35,0.5,0.6"
cd /workspace/cx; tag=$1; out=/workspace/sub_$tag; rm -rf $out
/venv/main/bin/python handoff/build_rt85.py $out --A $2 2>&1 | tail -3 | cut -c1-260
rm -rf $out/__pycache__; (cd $out && rm -f /workspace/submission_$tag.zip && zip -q -j /workspace/submission_$tag.zip solution.py weights.npz mgu16x.c mgu16x_avx2.so) && ls -la /workspace/submission_$tag.zip | awk '{print $5,$9}'
/venv/main/bin/python check_submission.py $out 40 2>&1 | tail -2
