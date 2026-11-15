#!/bin/bash
# full-length smoke test of the two packages the user is about to upload: all 937 V2 sequences through solution.py like the site (float32 parquet rows, one predict() per row).
# The scores are IN SAMPLE (production students have seen V2): only finiteness, amplitude and absence of crashes matter here.
cd /workspace/cx; PY=/venv/main/bin/python
for p in RT102sk_wlob5_fast_fixk_int8 RT101s_ct2_wlob4_fast_int8; do
  [ -d /workspace/out/$p ] || { echo "missing dir $p" >> logs/smoke_pk.log; continue; }
  $PY run_pkg_v2.py /workspace/out/$p SMK_${p%%_*} v2 14 > logs/smoke_${p%%_*}.log 2>&1
done
$PY - > logs/smoke_pk.log 2>&1 <<"PYEOF"
import numpy as np, sys
sys.path.insert(0, "/workspace/cx")
from fbm import *
for n in ("SMK_RT102sk", "SMK_RT101s", "HON5s_k"):
    P = np.load(PRED + n + ".npy", mmap_mode="r"); bad = 0; mx = 0.0; z = 0
    for s in V2:
        p = np.asarray(P[s], np.float32); bad += int((~np.isfinite(p)).sum()); mx = max(mx, float(np.abs(p).max())); z += int((np.abs(p[WARM:]).max(1) == 0).sum())
    print(n, "non-finite values:", bad, " max |prediction|:", round(mx, 3), " rows >= 99 with both outputs exactly 0:", z)
PYEOF
$PY cells.py 0,1,2,3 SMK_RT102sk SMK_RT101s HON5s_k 2>&1 | tail -n 3 >> logs/smoke_pk.log
echo SMOKE_DONE >> logs/smoke_pk.log
