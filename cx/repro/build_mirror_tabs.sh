#!/bin/bash
# Rebuild /workspace/cx/runs/mirror_tabs_v4.pt (mirror.MirrorT, --mirror exact) from the recovered tables.
# Needs runs/qpx_v2.pt (with the recovered true nw), runs/qdp.pt, runs/qtd_v4.pt (all from cx/repro/recover_tables.py),
# valid.parquet and data/valid_unit.npy.  NS=40 reproduces the archived cx/qt5/mk_mirror_tabs_v4.log table sizes exactly
# (r0 250894 109946 159405 847745 | r1 43026 69652 81159 787453 | r2 3720 34778 115658 685302 | r3 2647 21920 36264 443968).
# CPU only, ~2 min.  Checks: python /workspace/cx/qt4/mircheck.py ; python /workspace/cx/qt4/mircheck2.py /workspace/cx/runs/mirror_tabs_v4.pt
set -e
PY=${PY:-/venv/main/bin/python}
cd /workspace/cx/qt5
CUDA_VISIBLE_DEVICES= "$PY" mk_mirror_tabs.py 40
