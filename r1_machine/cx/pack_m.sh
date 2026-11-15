#!/bin/bash
# 11-10: build a package of the "mirror" family (kernel/solution of RT85: handoff/build_rt85.py).  Usage: pack_m.sh TAG "A specs" ["B swaps"]
#   e.g.  pack_m.sh RT86ab_mirror_int8 "runs/MA15MF_s96.pt:0.65,0.5,0.4 runs/MA25MF_s197.pt:0.35,0.5,0.6" "0:runs/MB15MF_s96.pt 1:runs/MB25MF_s197.pt"
cd /workspace/cx; tag=$1; out=/workspace/sub_$tag; rm -rf $out
if [ -n "$3" ]; then /venv/main/bin/python handoff/build_rt85.py $out --A $2 --Bswap $3 2>&1 | tail -4 | cut -c1-260; else /venv/main/bin/python handoff/build_rt85.py $out --A $2 2>&1 | tail -3 | cut -c1-260; fi
rm -rf $out/__pycache__; (cd $out && rm -f /workspace/submission_$tag.zip && zip -q -j /workspace/submission_$tag.zip solution.py weights.npz mgu16x.c mgu16x_avx2.so) && ls -la /workspace/submission_$tag.zip | awk '{print $5,$9}'
/venv/main/bin/python check_submission.py $out ${NCHK:-40} 2>&1 | tail -2
