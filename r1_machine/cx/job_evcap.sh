#!/bin/bash
# capacity-controlled dual-clock test at width d=192: EVA = H256 with 64 event units (192 row + 64 event) vs H256R = 256 row units; control pool LE8T (192 row).
# Usage: job_evcap.sh SEED1 SEED2
cd /workspace/cx; S=("$@")
./job_x.sh H256R "--cell mingru-H256" ${S[@]} && ./job_x.sh EVA "--cell mingru-H256-v64" ${S[@]}
