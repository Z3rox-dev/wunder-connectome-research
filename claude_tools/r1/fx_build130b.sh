#!/bin/bash
# RT130 = RT105 (site record .67294) with ONE change: on r3 the WL4 partner (0.45) is replaced by the labels-only WL5 production member WL5P_s96 (0.50 / 0.50).
# step 0: rebuild RT105 with the presumed command and compare every array with the uploaded package (proves the base is exactly RT105).
cd /workspace/cx; PY=/venv/main/bin/python
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"
ls -la runs/MA15CT2F_s96.pt runs/MA25CT2F_s197.pt runs_x/PW5CTMF_s96_ro.pt runs_p/PW5CTF_s197.pt runs_p/PW4CT2F_s197.pt runs_p/WL5P_s96.pt runs_p/WL5P_s197.pt 2>&1 | cut -c20-140
./build_gate.sh RT105chk "$A" runs_x/PW5CTMF_s96_ro.pt runs_p/PW5CTF_s197.pt "runs_p/PW5CTF_s197.pt:0.55 runs_p/PW4CT2F_s197.pt:0.45" 0.5 100 > logs/fx_b130_chk.log 2>&1
$PY - <<'PY'
import numpy as np
a = np.load('/workspace/out/RT105_wlob5_r3pair_r0gate_ro_int8/weights.npz'); b = np.load('/workspace/out/RT105chk/weights.npz')
print('files equal:', sorted(a.files) == sorted(b.files))
bad = [k for k in a.files if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
print('arrays that differ:', bad)
import hashlib
for f in ('solution.py', 'wlob5_c.c', 'mgu16x.c'):
    print(f, hashlib.md5(open('/workspace/out/RT105_wlob5_r3pair_r0gate_ro_int8/' + f, 'rb').read()).hexdigest() == hashlib.md5(open('/workspace/out/RT105chk/' + f, 'rb').read()).hexdigest())
PY
for s in 96 197; do
  ./build_gate.sh RT130_$s "$A" runs_x/PW5CTMF_s96_ro.pt runs_p/PW5CTF_s197.pt "runs_p/PW5CTF_s197.pt:0.5 runs_p/WL5P_s$s.pt:0.5" 0.5 100 > logs/fx_b130_$s.log 2>&1; tail -4 logs/fx_b130_$s.log | cut -c1-400
done
$PY - <<'PY'
import numpy as np
a = np.load('/workspace/out/RT105_wlob5_r3pair_r0gate_ro_int8/weights.npz'); b = np.load('/workspace/out/RT130_96/weights.npz')
print('RT130_96 vs RT105: arrays that differ:', [k for k in a.files if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])], ' new:', [k for k in b.files if k not in a.files])
PY
ls -la /workspace/out/submission_RT130_*.zip | cut -c20-140
echo B130_DONE
