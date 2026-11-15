#!/bin/bash
# RT131 = RT130 + the r0 gated partner is the labels-only member WL5P_s197 instead of the distilled WL5 (free: same engine count).
# RT132 = RT131 + r1: 0.5 distilled WL5 + 0.5 labels-only WL5P_s197 (same A-side net as the r0 partner; +25 us/row on r1 only).
cd /workspace/cx; PY=/venv/main/bin/python
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"; QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
WB="runs_x/PW5CTF_s197_ro.pt:0.5 runs_p/WL5P_s96.pt:0.5"
b() { n=$1; shift; V=/workspace/out/$n; rm -rf $V /workspace/out/submission_$n.zip
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_$n.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $A "$@" --WB $WB --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 3 | cut -c1-200
  rm -rf $V/__pycache__; md5sum /workspace/out/submission_$n.zip; ls -la /workspace/out/submission_$n.zip | cut -c25-80; }
b RT131 --WA runs_x/PW5CTMF_s96_ro.pt:0.0,1.0,1.0 runs_p/WL5P_s197.pt:1.0,0.0,0.0
b RT132 --WA runs_x/PW5CTMF_s96_ro.pt:0.0,0.5,1.0 runs_p/WL5P_s197.pt:1.0,0.5,0.0
$PY - <<'PY'
import numpy as np
a = np.load('/workspace/out/RT130/weights.npz')
for n in ('RT131', 'RT132'):
    b = np.load(f'/workspace/out/{n}/weights.npz')
    print(n, 'vs RT130: arrays that differ:', [k for k in a.files if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])])
    print('   A-side heads:', [np.round(b['a_wf%d' % i][:8], 3).tolist() for i in range(2)], ' KD body equal:', np.array_equal(a['a_wf0'][8:], b['a_wf0'][8:]))
    print('   B-side heads:', [np.round(b['b_wf%d' % i][:8], 3).tolist() for i in range(2)], ' a_qmix', b['a_qmix'].tolist(), 'a_mix', b['a_mix'].tolist())
PY
echo B131_DONE
