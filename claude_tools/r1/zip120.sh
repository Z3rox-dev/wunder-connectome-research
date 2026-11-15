#!/bin/bash
cd /workspace/out
for n in RT120 RT120sz; do
  rm -rf $n/__pycache__
  if [ $n = RT120 ]; then Z=submission_RT120_ct3_wlob5_r3pair_r0gatez_int8.zip; else Z=submission_RT120s_ct3_wlob5_fast_r0gatez_int8.zip; fi
  rm -f $Z; /venv/main/bin/python - <<PY
import zipfile, os
d = "$n"; z = zipfile.ZipFile("$Z", "w", zipfile.ZIP_DEFLATED, compresslevel=6)
for f in sorted(os.listdir(d)):
    assert os.path.isfile(os.path.join(d, f)), f
    z.write(os.path.join(d, f), f)
z.close(); print("$Z", [i.filename for i in zipfile.ZipFile("$Z").infolist()], os.path.getsize("$Z"))
PY
  md5sum $Z
done
grep -n "^Q_W15\|3e-2\|^P_T0\|^R_A0\|^M_A0" RT120/solution.py RT120sz/solution.py | cut -c1-160
