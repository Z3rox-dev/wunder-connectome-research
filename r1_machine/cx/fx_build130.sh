#!/bin/bash
# RT129 = RT124s + labels-only GLA partner (WLOB5GST_s300) 0.5 on r3 (production nets + honest partner); zip + full-length V2 smoke
cd /workspace/cx; PY=/venv/main/bin/python
QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"; G=audit_wl5/WLOB5GST_s300.pt
AF="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
N=RT129; V=/workspace/out/${N}base; rm -rf $V /workspace/out/$N
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AF --WA runs_x/PW5CT3_s197_w12.pt:1.0,1.0,1.0 --WB runs_x/PW5CT3_s197_w3a.pt:0.5 $G:0.5 --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 1
$PY mkrow2.py $V /workspace/out/$N x x x x x x x x x 0.0 | tail -n 1; rm -rf /workspace/out/$N/__pycache__ /workspace/out/submission_${N}base.zip
cd /workspace/out; Z=submission_RT129_ct3_wlob5_unmir_preFwl_ro13_r3labgla_r0gatez_int8.zip; rm -f $Z
/venv/main/bin/python - <<PY
import zipfile, os
d = "RT129"; z = zipfile.ZipFile("$Z", "w", zipfile.ZIP_DEFLATED, compresslevel=6)
for f in sorted(os.listdir(d)):
    assert os.path.isfile(os.path.join(d, f)), f
    z.write(os.path.join(d, f), f)
z.close(); print("$Z", [i.filename for i in zipfile.ZipFile("$Z").infolist()], os.path.getsize("$Z"))
PY
md5sum $Z; echo ZIP129_DONE
cd /workspace/cx; $PY run_pkg_v2.py /workspace/out/RT129 SMK_RT129 v2 14 > logs/fx_v2_RT129.log 2>&1; tail -n 1 logs/fx_v2_RT129.log
$PY - <<PY
import numpy as np, sys
sys.path.insert(0, "/workspace/cx")
from common import splits
v2 = np.sort(splits()["v2"]); A = np.asarray(np.load("/dev/shm/pred/SMK_RT129.npy", mmap_mode="r")[v2]).astype(np.float32)
print("SMK_RT129 finite", bool(np.isfinite(A).all()), "max|p| %.3f" % float(np.abs(A).max()), "zero rows after warm-up %d" % int((np.abs(A[:, 99:]).sum(-1) == 0).sum()))
PY
rm -f /dev/shm/pred/SMK_RT129.npy; echo SMOKE129_DONE
