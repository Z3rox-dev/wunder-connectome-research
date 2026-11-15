#!/bin/bash
# full V2 run + smoke report + routing check for the repacked packages of the night
cd /workspace/cx; PY=/venv/main/bin/python; L="RT175f RT176f RT177f RT178f"
for n in $L; do ( cd /workspace/out && rm -rf $n && mkdir $n && cd $n && python3 -c "import zipfile; zipfile.ZipFile(\"../$n.zip\").extractall(\".\")" ); done
for n in $L; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 9 > logs/smk_$n.log 2>&1 ) & done; wait
rm -f /dev/shm/pred/_mom_*.npy
for n in RT175f RT176f; do $PY fx_smk.py $n RT174f >> logs/smk_$n.log 2>&1; done
for n in RT177f RT178f; do $PY fx_smk.py $n RT117 >> logs/smk_$n.log 2>&1; done
for n in $L; do $PY fx_route_pq.py /workspace/out/$n /workspace/wnn_connectome_starterpack/datasets/valid.parquet data/valid_unit.npy >> logs/smk_$n.log 2>&1; done
echo SMKCHAIN_DONE > logs/smkchain_n1.done
