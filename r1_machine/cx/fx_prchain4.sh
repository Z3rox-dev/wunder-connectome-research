#!/bin/bash
# variant with readout endpoints 1.15 / 0.25: full V2 runs of RT196f and its two references; segment check; smoke; routing
cd /workspace/cx; PY=/venv/main/bin/python; L="RT196f RT183y025f RT183y115f"
for n in $L; do ( cd /workspace/out && mkdir -p $n && cd $n && python3 -c "import zipfile; zipfile.ZipFile(\"../$n.zip\").extractall(\".\")" ); done
for n in $L; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 10 > logs/smk_$n.log 2>&1 ) & done; wait
rm -f /dev/shm/pred/_mom_*.npy
$PY fx_prcheck.py v2 SMK_RT196f SMK_RT183y025f SMK_RT183y115f > logs/prcheck_RT196f.log 2>&1
OMP_NUM_THREADS=4 $PY fx_smk.py RT196f RT190f >> logs/smk_RT196f.log 2>&1
OMP_NUM_THREADS=2 $PY fx_route_pq.py /workspace/out/RT196f /workspace/wnn_connectome_starterpack/datasets/valid.parquet data/valid_unit.npy >> logs/smk_RT196f.log 2>&1
echo PRCHAIN4_DONE > logs/prchain4.done
