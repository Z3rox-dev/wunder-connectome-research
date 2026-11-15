#!/bin/bash
# 11-10 (s2): mask weights of the mirrored world (maskmodel2m.py) -> QDM2 s300-500 = QD recipe + exact mirror + mirrored-world weights. Markers in logs/qdm2_chain.status
cd /workspace/cx; export CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1; PY=/workspace/cx_lit_dae_nov09_env/bin/python; ST=logs/qdm2_chain.status; echo "START $(date -u +%H:%M)" >> $ST
$PY maskmodel2m.py all > logs/maskmodel2m.log 2>&1; grep -q MASKM_DONE logs/maskmodel2m.log || { echo "MASKM_FAIL $(date -u +%H:%M)" >> $ST; exit 1; }; echo "MASKM_DONE $(date -u +%H:%M)" >> $ST
PY=$PY CX_QTD=1 EXTRA="--mirror exact --pmirror 0.5 --maskwm pm2_mir" ./job_qtd.sh QDM2 300 400 500
echo "CHAIN_END $(date -u +%H:%M)" >> $ST
