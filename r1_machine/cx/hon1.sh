#!/bin/bash
# honest end-to-end audit of the delivery chain: package built from HONEST students (never exposed to V2), run like the site on V2, scored against the PyTorch training path
cd /workspace/cx; PY=/venv/main/bin/python
./build_w4.sh HON1 "runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35" "runs_h/STW4T_s96.pt:0.0,0.55,0.55 runs_h/STW4MT_s96.pt:0.0,0.45,0.45" "runs_h/STW4T_s96.pt:0.55 runs_h/STW2C_s96.pt:0.45" > logs/hon1_build.log 2>&1
[ -s /workspace/out/HON1/weights.npz ] || { echo HON1_BUILD_FAIL >> logs/hon1.log; exit 1; }
$PY run_pkg_v2.py /workspace/out/HON1 HON1_k v2 20 > logs/hon1_run.log 2>&1
CX_EVAL_BS=8 $PY infer_valid.py STW4MT_s96=runs_h/STW4MT_s96.pt > logs/hon1_infer.log 2>&1
$PY - > logs/hon1_mix.log 2>&1 <<'PYEOF'
import numpy as np
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
ld = lambda n: np.load(f'/dev/shm/pred/{n}.npy', mmap_mode='r'); out = np.zeros((1873, 20000, 2), np.float16)
mix = {0: [('STQU_s96', .65), ('STQU_s197', .35)], 1: [('STW4T_s96', .55), ('STW4MT_s96', .45)], 2: [('STW4T_s96', .55), ('STW4MT_s96', .45)], 3: [('STW4T_s96', .55), ('STW2C_s96', .45)]}
for r in range(4):
    i = np.flatnonzero(RV == r); acc = 0
    for n, w in mix[r]: acc = acc + w * np.asarray(ld(n)[i], np.float32)
    out[i] = acc.astype(np.float16)
np.save('/dev/shm/pred/HON1_t.npy', out); print('MIX_DONE')
PYEOF
$PY cells.py 0,1,2,3 HON1_k HON1_t > logs/hon1.log 2>&1
echo HON1_DONE >> logs/hon1.log
