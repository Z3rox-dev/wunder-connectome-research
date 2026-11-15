#!/bin/bash
# 11-10: build the RT84 family (near/far mixture-teacher students, int8 kernel of RT80). Usage: pack_v1.sh VARIANT   (VARIANT = N | X | F : F-step flavour of the students; F = prod_v1_s2.sh's in-sample-mixed F teacher)
# Packages: RT84{v}  = new A (2) + new B (2) + old LX third B ;  RT84{v}a = new A only (B of RT80) ;  RT84{v}b = new B only (A of RT80)
cd /workspace/cx; V=$1; v=$(echo $V | tr 'A-Z' 'a-z')
A15=runs/MA15${V}_s96.pt; A25=runs/MA25${V}_s197.pt; B15=runs/MB15${V}_s96.pt; B25=runs/MB25${V}_s197.pt
OA15=runs/PARF2TK15E_s96.pt; OA25=runs/PARF2TK25_s197.pt
for f in $A15 $A25 $B15 $B25; do [ -f $f ] || { echo "missing $f"; exit 1; }; done
mk() {  # mk TAG args...
  tag=$1; shift; out=/workspace/sub_$tag; rm -rf $out
  /venv/main/bin/python handoff/build_rt82.py $out "$@" 2>&1 | tail -2 | cut -c1-200
  rm -rf $out/__pycache__; (cd $out && rm -f /workspace/submission_$tag.zip && zip -q -j /workspace/submission_$tag.zip solution.py weights.npz mgu16x.c mgu16x_avx2.so) && ls -la /workspace/submission_$tag.zip | awk '{print $5,$9}'
}
mk RT84${v}_mix_AB_int8 --A $A15:0.65,0.5,0.4 $A25:0.35,0.5,0.6 --Bswap 0:$B15 1:$B25
mk RT84${v}a_mix_Aonly_int8 --A $A15:0.65,0.5,0.4 $A25:0.35,0.5,0.6
mk RT84${v}b_mix_Bonly_int8 --A $OA15:0.65,0.5,0.4 $OA25:0.35,0.5,0.6 --Bswap 0:$B15 1:$B25
