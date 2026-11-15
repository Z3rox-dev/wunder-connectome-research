#!/bin/bash
# r1 (session Fable): when the six CT2 students are done, build and verify automatically
#   RT101  = RT100r layout with the CT2 students (only the teacher differs from RT100r)
#   RT101s = fast reserve: r0 the same minGRU pair, r1/r2 ONE WorldLOB4 g80 student, r3 ONE WorldLOB4 g60 student
cd /workspace/cx; ST=/workspace/cx/logs/fb_status.txt; PY=/venv/main/bin/python
until grep -q '^CT2S_DONE' $ST; do grep -q '^CT2_FAIL students' $ST && { echo "RT101_FAIL students $(date -u +%FT%TZ)" >> $ST; exit 1; }; sleep 60; done
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"
for f in runs/MA15CT2F_s96.pt runs/MA25CT2F_s197.pt runs_p/PW4CT2MF_s96.pt runs_p/PW4MCT2MF_s197.pt runs_p/PW4CT2F_s197.pt runs_p/PW2CT2F_s300.pt; do [ -s $f ] || { echo "RT101_FAIL missing $f $(date -u +%FT%TZ)" >> $ST; exit 1; }; done
./build_w4.sh RT101_ct2_wlob4_vnni_int8 "$A" "runs_p/PW4CT2MF_s96.pt:0.0,0.55,0.55 runs_p/PW4MCT2MF_s197.pt:0.0,0.45,0.45" "runs_p/PW4CT2F_s197.pt:0.55 runs_p/PW2CT2F_s300.pt:0.45" > logs/build_rt101.log 2>&1
./build_w4.sh RT101s_ct2_wlob4_fast_int8 "$A" "runs_p/PW4CT2MF_s96.pt:0.0,1.0,1.0" "runs_p/PW4CT2F_s197.pt:1.0" > logs/build_rt101s.log 2>&1
[ -s /workspace/out/submission_RT101_ct2_wlob4_vnni_int8.zip ] && [ -s /workspace/out/submission_RT101s_ct2_wlob4_fast_int8.zip ] || { echo "RT101_FAIL build $(date -u +%FT%TZ)" >> $ST; exit 1; }
echo "RT101_BUILT $(date -u +%FT%TZ)" >> $ST
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w4_sub_main.py --zip /workspace/out/submission_RT101_ct2_wlob4_vnni_int8.zip --r0_cks runs/MA15CT2F_s96.pt:0.65 runs/MA25CT2F_s197.pt:0.35 --r12_cks runs_p/PW4CT2MF_s96.pt:0.55,0.55 runs_p/PW4MCT2MF_s197.pt:0.45,0.45 --r3_cks runs_p/PW4CT2F_s197.pt:0.55 runs_p/PW2CT2F_s300.pt:0.45 > logs/verify_rt101.log 2>&1
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w4_sub_main.py --zip /workspace/out/submission_RT101s_ct2_wlob4_fast_int8.zip --r0_cks runs/MA15CT2F_s96.pt:0.65 runs/MA25CT2F_s197.pt:0.35 --r12_cks runs_p/PW4CT2MF_s96.pt:1.0,1.0 --r3_cks runs_p/PW4CT2F_s197.pt:1.0 > logs/verify_rt101s.log 2>&1
n1=$(grep -c "GATE . PASS" logs/verify_rt101.log); n2=$(grep -c "GATE . PASS" logs/verify_rt101s.log)
echo "RT101_READY gates $n1/6 and $n2/6 $(date -u +%FT%TZ)" >> $ST
