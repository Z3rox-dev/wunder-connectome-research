#!/bin/bash
# full runs of the routed package and its two fixed-readout references on V2 (parquet float32 rows) and on the 400 hold pieces, then segment-by-segment check + smoke + routing
cd /workspace/cx; PY=/venv/main/bin/python; L="RT190f RT183y040f RT183y100f"
for n in $L; do ( cd /workspace/out && rm -rf $n && mkdir $n && cd $n && python3 -c "import zipfile; zipfile.ZipFile(\"../$n.zip\").extractall(\".\")" ); done
for n in $L; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 8 > logs/smk_$n.log 2>&1 ) & done; wait
rm -f /dev/shm/pred/_mom_*.npy
$PY fx_prcheck.py v2 SMK_RT190f SMK_RT183y040f SMK_RT183y100f > logs/prcheck_RT190f.log 2>&1
OMP_NUM_THREADS=4 $PY fx_smk.py RT190f RT183f >> logs/smk_RT190f.log 2>&1
OMP_NUM_THREADS=2 $PY fx_route_pq.py /workspace/out/RT190f /workspace/wnn_connectome_starterpack/datasets/valid.parquet data/valid_unit.npy >> logs/smk_RT190f.log 2>&1
for n in $L; do ( $PY fx_run_pkg_hold.py /workspace/out/$n HP_$n > logs/hold_$n.log 2>&1 ) & done; wait
$PY fx_prcheck.py hold HP_RT190f HP_RT183y040f HP_RT183y100f >> logs/prcheck_RT190f.log 2>&1
echo PRCHAIN_DONE > logs/prchain.done
