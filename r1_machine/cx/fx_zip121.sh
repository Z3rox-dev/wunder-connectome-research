#!/bin/bash
cd /workspace/out
mk() { n=$1; Z=$2; rm -rf $n/__pycache__; rm -f $Z; /venv/main/bin/python - <<PY
import zipfile, os
d = "$n"; z = zipfile.ZipFile("$Z", "w", zipfile.ZIP_DEFLATED, compresslevel=6)
for f in sorted(os.listdir(d)):
    assert os.path.isfile(os.path.join(d, f)), f
    z.write(os.path.join(d, f), f)
z.close(); print("$Z", [i.filename for i in zipfile.ZipFile("$Z").infolist()], os.path.getsize("$Z"))
PY
md5sum $Z; }
mk RT121s submission_RT121s_ct3_wlob5_unmir_fast_r0gatez_int8.zip
mk RT122s submission_RT122s_ct3_wlob5_unmir_preF_fast_r0gatez_int8.zip
mk RT121 submission_RT121_ct3_wlob5_unmir_r3pair_r0gatez_int8.zip
mk RT123s submission_RT123s_ct3_wlob5_unmir_preFwl_fast_r0gatez_int8.zip
