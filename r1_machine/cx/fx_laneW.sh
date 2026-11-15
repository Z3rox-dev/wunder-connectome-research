#!/bin/bash
# RT174f recipe with ONLY the teacher weight changed (kd 30 -> 1000): post-F bases, train + valid sequences of the regime, same epochs / lr as the record specialists.  Two lanes, lock-aware.
cd /workspace/cx; D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
( ./fx_prodv.sh 1000 4.0 0.0004 PW5CT6F_s96_r3w runs_x/PW5CT6F_s96.pt 3 rg80 96 --mirror ""
  ./fx_prodv.sh 1000 3.0 0.0002 PW5CT4F_s96_r0w $D/PW5CT4F_s96.pt 0 rg80 96 --mirror ""
  ./fx_prodv.sh 1000 3.0 0.0002 PW5CT4MF_s96_r1w $D/PW5CT4MF_s96.pt 1 rg80 96 $MIR ) &
sleep 5
( ./fx_prodv.sh 1000 4.0 0.0004 PW5GCT4F_s197_r3w $D/PW5GCT4F_s197.pt 3 gla 197 --mirror ""
  ./fx_prodv.sh 1000 2.0 0.0002 PW5CT4MF_s96_r2w $D/PW5CT4MF_s96.pt 2 rg80 96 $MIR ) &
wait
echo "LANEW_DONE $(date -u +%T)" >> logs/fx_chain.log
