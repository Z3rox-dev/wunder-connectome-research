#!/bin/bash
# RT117 family builder with free pool weights (extends fx_build170.sh): a net whose weight is 0 is left OUT of the package (single-net r1 / r3 = fast packages).
# usage: [R0P R1M R1U R2N R3A R3B MG2 Y0 Y2 Y3 W1M W1U W3A W3B] fx_build180.sh NAME      (net paths without .pt, relative to /workspace/cx; defaults = RT117)
cd /workspace/cx; PY=/venv/main/bin/python; N=${1:?name}; F=audit_wl5/agyF
R0P=${R0P:-$F/PW5CT4F_s96}; MG2=${MG2:-runs/MA25CT4F_s197.pt}; R1M=${R1M:-$F/PW5CT6MF_s197}; R1U=${R1U:-$F/PW5CT6F_s300}; R2N=${R2N:-$F/PW5CT6MF_s197}; R3A=${R3A:-runs_x/PW5CT6F_s96}; R3B=${R3B:-runs_x/PW5GCT6F_s197}
Y0=${Y0:-0.30}; Y2=${Y2:-0.15}; Y3=${Y3:-0.55}; W1M=${W1M:-0.5}; W1U=${W1U:-0.5}; W3A=${W3A:-0.55}; W3B=${W3B:-0.45}; T=/workspace/out/tmp_$N; rm -rf $T; mkdir -p $T
nz() { [ "$(echo "$1 > 0" | bc -l)" = 1 ]; }
$PY patch_ro.py $R0P.pt $T/r0p.pt W:0=$Y0 | tail -1; WA="$T/r0p.pt:1.0,0.0,0.0"
if nz $W1M; then [ -s $R1M.pt ] || { echo "missing $R1M"; exit 1; }; $PY patch_ro.py $R1M.pt $T/r1m.pt W:1=0.0 | tail -1; WA="$WA $T/r1m.pt:0.0,$W1M,0.0"; fi
if nz $W1U; then [ -s $R1U.pt ] || { echo "missing $R1U"; exit 1; }; $PY patch_ro.py $R1U.pt $T/r1u.pt W:1=0.0 | tail -1; WA="$WA $T/r1u.pt:0.0,$W1U,0.0"; fi
[ -s $R2N.pt ] || { echo "missing $R2N"; exit 1; }; $PY patch_ro.py $R2N.pt $T/r2n.pt W:2=$Y2 | tail -1; WA="$WA $T/r2n.pt:0.0,0.0,1.0"; WB=""
if nz $W3A; then [ -s $R3A.pt ] || { echo "missing $R3A"; exit 1; }; $PY patch_ro.py $R3A.pt $T/r3a.pt W:3=$Y3 | tail -1; WB="$WB $T/r3a.pt:$W3A"; fi
if nz $W3B; then [ -s $R3B.pt ] || { echo "missing $R3B"; exit 1; }; $PY patch_ro.py $R3B.pt $T/r3b.pt W:3=$Y3 | tail -1; WB="$WB $T/r3b.pt:$W3B"; fi
V=/workspace/out/$N; rm -rf $V /workspace/out/submission_$N.zip
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_$N.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg runs/MA15CT4F_s96.pt:0.65,0.65,0.65 $MG2:0.35,0.35,0.35 \
  --WA $WA --WB $WB --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "0.85,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0" 2>&1 | grep -v Warning | tail -n 1 | cut -c1-140; rm -rf $V/__pycache__ $T
echo "nets: r0 $R0P($Y0) | r1 $W1M $R1M + $W1U $R1U (0) | r2 $R2N($Y2) | r3 $W3A $R3A + $W3B $R3B ($Y3)"
md5sum /workspace/out/submission_$N.zip; ls -la /workspace/out/submission_$N.zip | cut -c25-90; echo BUILD180_DONE
