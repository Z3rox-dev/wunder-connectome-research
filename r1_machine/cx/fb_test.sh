#!/bin/bash
# r1: does a package still start when the shipped .so cannot be used and the fallback is compiled by another gcc?   usage: fb_test.sh PKGDIR gcc-NN
P=$1; G=$2; T=$(mktemp -d); cp -r $P $T/pkg; rm -f $T/pkg/mgu16x_avx2.so; mkdir $T/bin; ln -s $(which $G) $T/bin/gcc
cd $T && PATH=$T/bin:$PATH /venv/main/bin/python - <<PY 2>&1 | tail -n 1
import importlib.util, numpy as np, sys
spec = importlib.util.spec_from_file_location('s', '$T/pkg/solution.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
try:
    m = mod.PredictionModel(); print('$(basename $P) without .so, $G fallback: STARTS OK')
except Exception as e: print('$(basename $P) without .so, $G fallback: FAILS ->', repr(e)[:80])
PY
rm -rf $T
