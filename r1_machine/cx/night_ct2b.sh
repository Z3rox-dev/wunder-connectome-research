#!/bin/bash
# r1 (session Fable), 11-13: WorldLOB4 members -> predictions -> honest teacher-level table -> CT2.
# Share b of WL4 inside the WorldLOB part, per regime, from a COARSE rule on the cross-fitted honest table (no per-cell tuning):
#   cross-fitted gain over CTF >= +2e-4 -> 0.6 ; between 0 and +2e-4 -> 0.3 ; <= 0 -> 0.0 (that regime keeps the CT teacher).
cd /workspace/cx
export OMP_NUM_THREADS=4 TORCH_NT=6 CX_EVAL_BS=12 CX_FASTSCAN=1
PY=/venv/main/bin/python; ST=/workspace/cx/logs/fb_status.txt
until grep -q '^WL4M_DONE' $ST 2>/dev/null && grep -q '^WL4M2_DONE' $ST 2>/dev/null; do sleep 20; done
for n in WL4P_s96 WL4P_s197 WL4P_s300 WL4V1_s96 WL4V1_s197 WL4V1_s300 WL4V2_s96 WL4V2_s197 WL4V2_s300; do [ -s runs_p/$n.pt ] || { echo "CT2_FAIL missing $n $(date -u +%FT%TZ)" >> $ST; exit 1; }; done
echo "CT2_PREDICT_START $(date -u +%FT%TZ)" >> $ST
$PY build_ct2.py predict > logs/ct2_predict.log 2>&1
grep -q PREDICT_DONE logs/ct2_predict.log || { echo "CT2_FAIL predict $(date -u +%FT%TZ)" >> $ST; exit 1; }
echo "CT2_SCORE_START $(date -u +%FT%TZ)" >> $ST
$PY build_ct2.py score > logs/ct2_score.log 2>&1
B=$($PY - <<'PYEOF'
import re
b = []
for r in range(4):
    g = None
    for l in open('logs/ct2_score.log'):
        m = re.match(r'r%d: best b on halves .* cross-fitted gain over CTF ([+-][0-9.]+)e-4' % r, l)
        if m: g = float(m.group(1))
    b.append('0.6' if g is None else ('0.6' if g >= 2 else ('0.3' if g > 0 else '0.0')))
print(','.join(b))
PYEOF
)
[ -n "${CT2_B}" ] && B=$CT2_B
echo "CT2_B $B $(date -u +%FT%TZ)" >> $ST
$PY build_ct2.py build $B > logs/ct2_build.log 2>&1
grep -q CT2_READY logs/ct2_build.log && echo "CT2_READY $(date -u +%FT%TZ) b=$B" >> $ST || echo "CT2_FAIL build $(date -u +%FT%TZ)" >> $ST
