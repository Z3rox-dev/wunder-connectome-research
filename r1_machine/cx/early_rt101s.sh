#!/bin/bash
# r1 (session Fable): build and verify the FAST package RT101s as soon as its four students exist (does not wait for the pair layout's last student).
cd /workspace/cx; ST=/workspace/cx/logs/fb_status.txt; PY=/venv/main/bin/python
until grep -q "^DONE" logs/PW4CT2MF_s96.log 2>/dev/null && grep -q "^DONE" logs/PW4CT2F_s197.log 2>/dev/null && [ -s runs_p/PW4CT2MF_s96.pt ] && [ -s runs_p/PW4CT2F_s197.pt ]; do sleep 15; done
sleep 5
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"
./build_w4.sh RT101s_ct2_wlob4_fast_int8 "$A" "runs_p/PW4CT2MF_s96.pt:0.0,1.0,1.0" "runs_p/PW4CT2F_s197.pt:1.0" > logs/build_rt101s_early.log 2>&1
[ -s /workspace/out/submission_RT101s_ct2_wlob4_fast_int8.zip ] || { echo "RT101S_FAIL build $(date -u +%FT%TZ)" >> $ST; exit 1; }
cp /workspace/out/submission_RT101s_ct2_wlob4_fast_int8.zip /workspace/out/submission_RT101s_ct2_wlob4_fast_int8.early.zip
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w4_sub_main.py --zip /workspace/out/submission_RT101s_ct2_wlob4_fast_int8.early.zip --r0_cks runs/MA15CT2F_s96.pt:0.65 runs/MA25CT2F_s197.pt:0.35 --r12_cks runs_p/PW4CT2MF_s96.pt:1.0,1.0 --r3_cks runs_p/PW4CT2F_s197.pt:1.0 > logs/verify_rt101s_early.log 2>&1
n=$(grep -c "GATE . PASS" logs/verify_rt101s_early.log)
echo "RT101S_READY gates $n/6 $(date -u +%FT%TZ)" >> $ST
