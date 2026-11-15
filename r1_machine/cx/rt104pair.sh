#!/bin/bash
# r1 (session Fable), 11-13: after RT104s (CT3 students, fast layout) build the layout that just set the site record (RT102_wlob5_r3pair = .67274):
#   r0 minGRU pair, r1/r2 one WL5 (PW5CT3MF_s96), r3 .55 WL5 (PW5CT3F_s197) + .45 WL4 (PW4CT2F_s197, the same second network as in RT102).   CPU only.
cd /workspace/cx; PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
st() { echo "$1 $(date -u +%FT%TZ)" >> $ST; }
until grep -q "^RT104S_READY" $ST; do grep -q -E "^(RT104S_FAIL|CT3S_FAIL|CT3T_FAIL|CT3_STOP)" $ST && exit 1; sleep 20; done
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"; R0="runs/MA15CT2F_s96.pt:0.65 runs/MA25CT2F_s197.pt:0.35"; R0N=ct2
if grep "^RT104S_READY" $ST | tail -n 1 | grep -q "r0=ct3"; then A="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"; R0="runs/MA15CT3F_s96.pt:0.65 runs/MA25CT3F_s197.pt:0.35"; R0N=ct3; fi
md5sum agy_exp/wlob5_c.c | grep -q "^167187d3f1d1288bb8477e839b570d5b" || { st "RT104P_FAIL kernel is not the patched one"; exit 1; }
grep -q "3e-2" agy_exp/build_wlob5_sub.py || { st "RT104P_FAIL builder without the fallback tolerance"; exit 1; }
N=RT104_ct3_wlob5_r3pair_int8
./build_w5.sh $N "$A" "runs_p/PW5CT3MF_s96.pt:0.0,1.0,1.0" "runs_p/PW5CT3F_s197.pt:0.55 runs_p/PW4CT2F_s197.pt:0.45" > logs/build_rt104p.log 2>&1
[ -s /workspace/out/submission_$N.zip ] || { st "RT104P_FAIL build"; exit 1; }
st "RT104P_BUILT r0=$R0N"
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w5_sub.py --zip /workspace/out/submission_$N.zip --r0_cks $R0 --r12_cks runs_p/PW5CT3MF_s96.pt:1.0,1.0 --r3_cks runs_p/PW5CT3F_s197.pt:0.55 runs_p/PW4CT2F_s197.pt:0.45 > logs/verify_rt104p.log 2>&1
st "RT104P_READY gates $(grep -c 'GATE . PASS' logs/verify_rt104p.log)/6 r0=$R0N"
