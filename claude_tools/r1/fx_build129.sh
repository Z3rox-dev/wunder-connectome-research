#!/bin/bash
# honest twins (clean on hold) of two variants of the r3 pair:
#   HP3g = HP0 + labels-only GLA partner (WLOB5GST_s300) 0.5 on r3          (torch level: r3 +38.5 against +33.2 of the RG partner)
#   HP3b = HP3 with r0 served by the minGRU pair alone (no gated WL5 partner): saves the WL5 cost on r0
#   HP3w = HP3 with r0 served by the WL5 alone (no minGRU pair)
cd /workspace/cx; PY=/venv/main/bin/python
L=audit_wl5/WLOB5ST_s300.pt; G=audit_wl5/WLOB5GST_s300.pt
AH="runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35"
b() { N=$1; QM=$2; QW=$3; shift 3; V=/workspace/out/${N}base; rm -rf $V /workspace/out/$N
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip "$@" --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 2
  $PY mkrow2.py $V /workspace/out/$N x x x x x x x x x $QW | tail -n 1; rm -rf /workspace/out/$N/__pycache__ /workspace/out/submission_${N}base.zip; }
b HP3g "0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0" 0.0 --A_mg $AH --WA runs_x/STW5T_s96_w12.pt:1.0,1.0,1.0 --WB runs_x/STW5T_s96_w3a.pt:0.5 $G:0.5
b HP3b "0,0,0,0;1,1,1,0;1,1,1,0;0,0,0,0" x --A_mg $AH --WA runs_x/STW5T_s96_w12.pt:1.0,1.0,1.0 --WB runs_x/STW5T_s96_w3a.pt:0.5 $L:0.5
b HP3w "1,1,1,0;1,1,1,0;1,1,1,0;0,0,0,0" 0.0 --A_mg $AH --WA runs_x/STW5T_s96_w12.pt:1.0,1.0,1.0 --WB runs_x/STW5T_s96_w3a.pt:0.5 $L:0.5
echo BUILT_ALL
for n in HP3g HP3b HP3w; do [ -s /workspace/out/$n/weights.npz ] && ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 8 > logs/fx_hold_$n.log 2>&1 ) & done; wait
$PY fx_hj.py HP0 HP3 HP3g HP3b HP3w > logs/fx_build129_hj.log 2>&1
for n in HP3 HP3b HP3w; do $PY run_pkg_v2.py /workspace/out/$n ${n}_k v2 20 > logs/fx_v2_$n.log 2>&1; done
$PY cells.py 0,1,2,3 HG1_k HP3_k HP3b_k HP3w_k > logs/fx_build129_v2.log 2>&1
echo BUILD129_DONE
