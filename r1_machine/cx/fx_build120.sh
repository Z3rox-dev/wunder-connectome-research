#!/bin/bash
# RT120 = CT3 students (as RT104) + age-gated WL5 partner on r0 (as RT105) + z-only readout on r2 + z readout of the r0 partner; NO temperature on r3.
cd /workspace/cx; PY=/venv/main/bin/python
[ -s runs_x/PW5CT3MF_s96_ro.pt ] || $PY patch_ro.py runs_p/PW5CT3MF_s96.pt runs_x/PW5CT3MF_s96_ro.pt W:2=0.0
A="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
./build_gate.sh RT120base "$A" runs_x/PW5CT3MF_s96_ro.pt runs_p/PW5CT3F_s197.pt "runs_p/PW5CT3F_s197.pt:0.55 runs_p/PW4CT2F_s197.pt:0.45" 0.5 100
$PY mkrow2.py /workspace/out/RT120base /workspace/out/RT120 x x x x x x x x x 0.0
# variants for the hold judge: gate without the partner-z rule, and single WL5 on r3
./build_gate.sh RT120s "$A" runs_x/PW5CT3MF_s96_ro.pt runs_p/PW5CT3F_s197.pt "runs_p/PW5CT3F_s197.pt:1.0" 0.5 100
$PY mkrow2.py /workspace/out/RT120s /workspace/out/RT120sz x x x x x x x x x 0.0
for n in RT120 RT120base RT120sz; do rm -rf /workspace/out/$n/__pycache__; ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 14 > logs/fx_hold_$n.log 2>&1 ) & done; wait
$PY fx_hj.py RT104 RT120 RT120base RT120sz RT105 RT102 RT104s RT103 > logs/fx_hj_120.log 2>&1
echo BUILD120_DONE >> logs/fx_hj_120.log
