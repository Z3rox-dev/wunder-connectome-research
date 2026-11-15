#!/bin/bash
# r1 (session Fable): after the WorldLOB4 production members: predictions -> honest teacher-level table -> second-generation teacher CT2 (default share of WL4 inside the WorldLOB part = 0.6)
cd /workspace/cx
export OMP_NUM_THREADS=4 TORCH_NT=6 CX_EVAL_BS=12 CX_FASTSCAN=1
PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
until grep -q '^WL4M_DONE' $ST 2>/dev/null && grep -q '^WL4M2_DONE' $ST 2>/dev/null; do sleep 60; done
echo "CT2_PREDICT_START $(date -u +%FT%TZ)" >> $ST
$PY build_ct2.py predict > logs/ct2_predict.log 2>&1
grep -q PREDICT_DONE logs/ct2_predict.log || { echo "CT2_FAIL predict $(date -u +%FT%TZ)" >> $ST; exit 1; }
$PY build_ct2.py score > logs/ct2_score.log 2>&1
B=${CT2_B:-0.6,0.6,0.6,0.6}
$PY build_ct2.py build $B > logs/ct2_build.log 2>&1
grep -q CT2_READY logs/ct2_build.log && echo "CT2_READY $(date -u +%FT%TZ) b=$B" >> $ST || echo "CT2_FAIL build $(date -u +%FT%TZ)" >> $ST
