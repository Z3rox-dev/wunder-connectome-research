#!/bin/bash
# r1 (session Fable), 11-13: rebuild the three delivered packages with the robust template (fallback self-test tolerance 3e-2; weights, .so and .c unchanged), verify the 6 gates, test the fallback with gcc-10 / gcc-14.
cd /workspace/cx; PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt; O=/workspace/out; mkdir -p $O/old_tol
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"; R0="runs/MA15CT2F_s96.pt:0.65 runs/MA25CT2F_s197.pt:0.35"
for n in RT101s_ct2_wlob4_fast_int8 RT101_ct2_wlob4_vnni_int8 RT102sk_wlob5_fast_fixk_int8; do cp -n $O/submission_$n.zip $O/old_tol/; done
./build_w4.sh RT101s_ct2_wlob4_fast_int8 "$A" "runs_p/PW4CT2MF_s96.pt:0.0,1.0,1.0" "runs_p/PW4CT2F_s197.pt:1.0" > logs/rb_rt101s.log 2>&1
./build_w4.sh RT101_ct2_wlob4_vnni_int8 "$A" "runs_p/PW4CT2MF_s96.pt:0.0,0.55,0.55 runs_p/PW4MCT2MF_s197.pt:0.0,0.45,0.45" "runs_p/PW4CT2F_s197.pt:0.55 runs_p/PW2CT2F_s300.pt:0.45" > logs/rb_rt101.log 2>&1
./build_w5.sh RT102sk_wlob5_fast_fixk_int8 "$A" "runs_p/PW5CTMF_s96.pt:0.0,1.0,1.0" "runs_p/PW5CTF_s197.pt:1.0" > logs/rb_rt102sk.log 2>&1
for n in RT101s_ct2_wlob4_fast_int8 RT101_ct2_wlob4_vnni_int8 RT102sk_wlob5_fast_fixk_int8; do echo "== $n"; $PY cmp_npz.py $O/old_tol/submission_$n.zip $O/submission_$n.zip | tail -n 6; done > logs/rb_cmp.log 2>&1
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w4_sub_main.py --zip $O/submission_RT101s_ct2_wlob4_fast_int8.zip --r0_cks $R0 --r12_cks runs_p/PW4CT2MF_s96.pt:1.0,1.0 --r3_cks runs_p/PW4CT2F_s197.pt:1.0 > logs/rb_verify_rt101s.log 2>&1
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w4_sub_main.py --zip $O/submission_RT101_ct2_wlob4_vnni_int8.zip --r0_cks $R0 --r12_cks runs_p/PW4CT2MF_s96.pt:0.55,0.55 runs_p/PW4MCT2MF_s197.pt:0.45,0.45 --r3_cks runs_p/PW4CT2F_s197.pt:0.55 runs_p/PW2CT2F_s300.pt:0.45 > logs/rb_verify_rt101.log 2>&1
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w5_sub.py --zip $O/submission_RT102sk_wlob5_fast_fixk_int8.zip --r0_cks $R0 --r12_cks runs_p/PW5CTMF_s96.pt:1.0,1.0 --r3_cks runs_p/PW5CTF_s197.pt:1.0 > logs/rb_verify_rt102sk.log 2>&1
for n in RT101s_ct2_wlob4_fast_int8 RT101_ct2_wlob4_vnni_int8 RT102sk_wlob5_fast_fixk_int8; do for g in gcc-10 gcc-14; do ./fb_test.sh $O/$n $g; done; done > logs/rb_fallback.log 2>&1
echo "REBUILD_TOL_DONE gates $(grep -c 'GATE . PASS' logs/rb_verify_rt101s.log)/6 $(grep -c 'GATE . PASS' logs/rb_verify_rt101.log)/6 $(grep -c 'GATE . PASS' logs/rb_verify_rt102sk.log)/6 fallback_ok $(grep -c 'STARTS OK' logs/rb_fallback.log)/6 $(date -u +%FT%TZ)" >> $ST
