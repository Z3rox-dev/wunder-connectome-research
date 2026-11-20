"""Score submission packages exactly as shipped (solution.py + C kernels, row by row, 1 thread per sequence) on the 937
V2 validation sequences with the official metric, using cx/agy_exp/eval_pkg_v2.py.
Note: the production nets are trained on ALL of valid (as in the competition), so V2 here is an in-sample check of the
pipeline, used to compare the rebuilt package with the shipped one (reference: shipped RT125v6 V2 = 0.72016).
usage: eval_package.py PKG.zip [PKG2.zip ...]"""
import os
import subprocess
import sys
import tempfile
import zipfile

args = []
tmp = tempfile.mkdtemp(prefix='evalpkg_')
for i, z in enumerate(sys.argv[1:]):
    d = os.path.join(tmp, f'p{i}')
    zipfile.ZipFile(z).extractall(d)
    args.append(f'{os.path.basename(z).replace("submission_", "")[:28]}={d}')
nproc = str(max(1, (os.cpu_count() or 8) - 4))
sys.exit(subprocess.call(['/venv/main/bin/python', '-u', '/workspace/cx/agy_exp/eval_pkg_v2.py', '--np', nproc] + args, cwd='/workspace/cx'))
