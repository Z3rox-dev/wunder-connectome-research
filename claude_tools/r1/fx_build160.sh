#!/bin/bash
# RT160 = RT154 with every WL5 net replaced by its regime specialist (production fine-tunes):
#   r0 gate partner PW5CT4F_s300_r0 (own readout, share .85) | r1 = .5 PW5CT4MF_s96_r1 + .5 PW5CT4F_s300_r1 (z readout) | r2 = PW5CT4MF_s96_r2 (own readout) | r3 = RG PW5CT6F_s96_r3 + GLA PW5GCT4F_s197_r3 (w15 .85)
# usage: fx_build160.sh NAME [W3A W3B]     (r3 weights, default 0.557 0.456 = .55/.45 times 1.013 for the amplitude of the .85 readout)
cd /workspace/cx; PY=/venv/main/bin/python; N=${1:-RT160}; W3A=${2:-0.557}; W3B=${3:-0.456}
X=runs_x; QM85="0.85,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
AX="runs/MA15CT4F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
for f in PW5CT4F_s300_r0 PW5CT4MF_s96_r1 PW5CT4F_s300_r1 PW5CT4MF_s96_r2 PW5CT6F_s96_r3 PW5GCT4F_s197_r3; do [ -s $X/$f.pt ] || { echo "missing $f"; exit 1; }; done
$PY patch_ro.py $X/PW5CT4MF_s96_r1.pt $X/PW5CT4MF_s96_r1_z.pt W:1=0.0 | tail -1
$PY patch_ro.py $X/PW5CT4F_s300_r1.pt $X/PW5CT4F_s300_r1_z.pt W:1=0.0 | tail -1
$PY patch_ro.py $X/PW5CT6F_s96_r3.pt $X/PW5CT6F_s96_r3_y85.pt W:3=0.85 | tail -1
$PY patch_ro.py $X/PW5GCT4F_s197_r3.pt $X/PW5GCT4F_s197_r3_y85.pt W:3=0.85 | tail -1
$PY - <<'PY'
import torch
for n in ('PW5CT4F_s300_r0', 'PW5CT4MF_s96_r2'):
    ck = torch.load(f'/workspace/cx/runs_x/{n}.pt', weights_only=False, map_location='cpu'); print(n, 'w15 after the fine-tune:', [round(float(v), 3) for v in ck['sd']['w15']])
PY
V=/workspace/out/$N; rm -rf $V /workspace/out/submission_$N.zip
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_$N.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AX \
  --WA $X/PW5CT4F_s300_r0.pt:1.0,0.0,0.0 $X/PW5CT4MF_s96_r1_z.pt:0.0,0.5,0.0 $X/PW5CT4F_s300_r1_z.pt:0.0,0.5,0.0 $X/PW5CT4MF_s96_r2.pt:0.0,0.0,1.0 \
  --WB $X/PW5CT6F_s96_r3_y85.pt:$W3A $X/PW5GCT4F_s197_r3_y85.pt:$W3B --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM85" 2>&1 | grep -v Warning | tail -n 1 | cut -c1-140; rm -rf $V/__pycache__
$PY - <<PY
import numpy as np
b = np.load("/workspace/out/$N/weights.npz"); a = np.load("/workspace/out/RT154/weights.npz")
i = 0
while f"a_wf{i}" in b.files: print("  a_wf%d head" % i, np.round(b[f"a_wf{i}"][:8], 3).tolist()); i += 1
print("  b heads", [np.round(b[f"b_wf{j}"][:8], 3).tolist() for j in range(2)], " a_qmix r0", b["a_qmix"][0].tolist(), " a_mix", b["a_mix"].tolist())
mg = [k for k in a.files if k.startswith("a_") and not k.startswith(("a_w", "a_q", "a_mix"))]; print("  minGRU side equal to RT154:", all(np.array_equal(a[k], b[k]) for k in mg))
PY
md5sum /workspace/out/submission_$N.zip; ls -la /workspace/out/submission_$N.zip | cut -c25-90; echo BUILD160_DONE
