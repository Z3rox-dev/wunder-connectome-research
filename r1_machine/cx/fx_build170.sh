#!/bin/bash
# RT117 family in the two-pool layout (minGRU pair MA15CT4F .65 + MA25CT3F .35, r0 gate .85 up to 100 rows):
#   defaults reproduce agy's RT117: r0 partner PW5CT4F_s96 (w15 .30), second minGRU MA25CT4F_s197 | r1 = .5 PW5CT6MF_s197 + .5 PW5CT6F_s300 (w15 0) | r2 = PW5CT6MF_s197 (w15 .15) | r3 = .55 PW5CT6F_s96 + .45 PW5GCT6F_s197 (w15 .55)
# usage: [R0P=.. R1M=.. R1U=.. R2N=.. R3A=.. R3B=.. Y0=.30 Y2=.15 Y3=.55 W3A=.55 W3B=.45] fx_build170.sh NAME      (net paths without .pt, relative to /workspace/cx)
cd /workspace/cx; PY=/venv/main/bin/python; N=${1:?name}; F=audit_wl5/agyF
R0P=${R0P:-$F/PW5CT4F_s96}; MG2=${MG2:-runs/MA25CT4F_s197.pt}; R1M=${R1M:-$F/PW5CT6MF_s197}; R1U=${R1U:-$F/PW5CT6F_s300}; R2N=${R2N:-$F/PW5CT6MF_s197}; R3A=${R3A:-runs_x/PW5CT6F_s96}; R3B=${R3B:-runs_x/PW5GCT6F_s197}
Y0=${Y0:-0.30}; Y2=${Y2:-0.15}; Y3=${Y3:-0.55}; W3A=${W3A:-0.55}; W3B=${W3B:-0.45}; T=/workspace/out/tmp_$N; rm -rf $T; mkdir -p $T
for f in $R0P $R1M $R1U $R2N $R3A $R3B; do [ -s $f.pt ] || { echo "missing $f"; exit 1; }; done
$PY patch_ro.py $R0P.pt $T/r0p.pt W:0=$Y0 | tail -1; $PY patch_ro.py $R1M.pt $T/r1m.pt W:1=0.0 | tail -1; $PY patch_ro.py $R1U.pt $T/r1u.pt W:1=0.0 | tail -1
$PY patch_ro.py $R2N.pt $T/r2n.pt W:2=$Y2 | tail -1; $PY patch_ro.py $R3A.pt $T/r3a.pt W:3=$Y3 | tail -1; $PY patch_ro.py $R3B.pt $T/r3b.pt W:3=$Y3 | tail -1
V=/workspace/out/$N; rm -rf $V /workspace/out/submission_$N.zip
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_$N.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg runs/MA15CT4F_s96.pt:0.65,0.65,0.65 $MG2:0.35,0.35,0.35 \
  --WA $T/r0p.pt:1.0,0.0,0.0 $T/r1m.pt:0.0,0.5,0.0 $T/r1u.pt:0.0,0.5,0.0 $T/r2n.pt:0.0,0.0,1.0 \
  --WB $T/r3a.pt:$W3A $T/r3b.pt:$W3B --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "0.85,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0" 2>&1 | grep -v Warning | tail -n 1 | cut -c1-140; rm -rf $V/__pycache__ $T
echo "nets: r0 $R0P($Y0) r1 $R1M + $R1U (0) r2 $R2N($Y2) r3 $W3A $R3A + $W3B $R3B ($Y3)"
md5sum /workspace/out/submission_$N.zip; ls -la /workspace/out/submission_$N.zip | cut -c25-90; echo BUILD170_DONE
