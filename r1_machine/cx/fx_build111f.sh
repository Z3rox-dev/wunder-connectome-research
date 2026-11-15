#!/bin/bash
# RT111F = agy's RT111 (rebuilt here array by array) with the two CT4 WL5 students AFTER the F step (cross-fitted CT3F valid teacher); same readout patch, same r0 pair, same weights.
# RT134  = RT105 (exact base: r0, r1, r2 untouched) with the r3 pair replaced by the r3 pair of RT111F: 0.55 PW5CT4F_s96_ro (CT4, RG, after F) + 0.45 PW5GCT4F_s197_ro (CT4, GLA, after F).
cd /workspace/cx; PY=/venv/main/bin/python
for n in PW5CT4F_s96 PW5GCT4F_s197; do [ -s runs_x/$n.pt ] || { echo "missing $n"; exit 1; }; $PY patch_ro.py runs_x/$n.pt runs_x/${n}_ro.pt W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.85 | tail -1; done
QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
A3="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
V=/workspace/out/RT111F; rm -rf $V /workspace/out/submission_RT111F.zip
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_RT111F.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $A3 --W runs_x/PW5CT4F_s96_ro.pt:1.0,1.0,1.0,0.55 runs_x/PW5GCT4F_s197_ro.pt:0.0,0.0,0.0,0.45 --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 1 | cut -c1-200
rm -rf $V/__pycache__
A2="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"
$PY patch_ro.py runs_x/PW5GCT4F_s197.pt runs_x/PW5GCT4F_s197_w3.pt W:3=0.85 | tail -1
./build_gate.sh RT134 "$A2" runs_x/PW5CTMF_s96_ro.pt runs_p/PW5CTF_s197.pt "runs_x/PW5CT4F_s96_ro.pt:0.55 runs_x/PW5GCT4F_s197_ro.pt:0.45" 0.5 100 > logs/fx_b134.log 2>&1; tail -3 logs/fx_b134.log | cut -c1-260; rm -rf /workspace/out/RT134/__pycache__
$PY - <<'PY'
import numpy as np
a = np.load('/workspace/out/RT111_agy/weights.npz'); b = np.load('/workspace/out/RT111F/weights.npz')
print('RT111F vs RT111: arrays that differ:', [k for k in a.files if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])], ' heads:', [np.round(b['w_wf%d' % i][:8], 3).tolist() for i in range(2)])
a = np.load('/workspace/out/RT105_wlob5_r3pair_r0gate_ro_int8/weights.npz'); b = np.load('/workspace/out/RT134/weights.npz')
print('RT134 vs RT105: arrays that differ:', [k for k in a.files if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])], ' B heads:', [np.round(b['b_wf%d' % i][:8], 3).tolist() for i in range(2)])
PY
md5sum /workspace/out/submission_RT111F.zip /workspace/out/submission_RT134.zip; ls -la /workspace/out/submission_RT111F.zip /workspace/out/submission_RT134.zip | cut -c25-90
for n in RT111F RT134; do $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 10 > logs/smoke_$n.log 2>&1; tail -1 logs/smoke_$n.log; done
$PY fx_smk.py RT111F RT111 2>&1 | tail -6; $PY fx_smk.py RT134 RT105 2>&1 | tail -6
echo B111F_DONE
