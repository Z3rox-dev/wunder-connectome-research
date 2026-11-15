#!/bin/bash
# RT127 rebuilt with the z readout of the label-only net on r1 (W:1=0), then zips of RT126 / RT127 and full-length V2 smoke
cd /workspace/cx; PY=/venv/main/bin/python
QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"; L=audit_wl5/WLOB5ST_s300.pt
$PY patch_ro.py $L runs_x/L5_w12.pt W:1=0.0 W:2=0.0 | tail -n 1
AF="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
N=RT127; V=/workspace/out/${N}base; rm -rf $V /workspace/out/$N
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AF --WA runs_x/PW5CT3_s197_w12.pt:1.0,0.5,1.0 runs_x/L5_w12.pt:0.0,0.5,0.0 --WB runs_x/PW5CT3_s197_w3a.pt:0.5 $L:0.5 --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 1
$PY mkrow2.py $V /workspace/out/$N x x x x x x x x x 0.0 | tail -n 1; rm -rf /workspace/out/$N/__pycache__ /workspace/out/RT126/__pycache__ /workspace/out/submission_${N}base.zip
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
mk RT126 submission_RT126_ct3_wlob5_unmir_preFwl_ro13_r3lab_r0gatez_int8.zip
mk RT127 submission_RT127_ct3_wlob5_unmir_preFwl_ro13_r13lab_r0gatez_int8.zip
echo ZIP126_DONE
cd /workspace/cx
for n in RT126 RT127; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 14 > logs/fx_v2_$n.log 2>&1 ) & done; wait
$PY fx_run_pkg_hold.py /workspace/out/RT127 RT127 12 > logs/fx_hold_RT127.log 2>&1
for n in RT126 RT127; do tail -n 2 logs/fx_v2_$n.log | cut -c1-200; done
echo SMOKE126_DONE
