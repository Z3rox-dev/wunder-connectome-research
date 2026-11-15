"""r1: how far is a FALLBACK build (what solution.py compiles on the spot when the shipped .so is rejected) from the self-test reference, for several gcc versions and flag sets?
usage: st_gcc.py PKGDIR [gcc ...]"""
import numpy as np, sys, os, importlib.util, ctypes as C, subprocess, tempfile
from pathlib import Path
sub = Path(sys.argv[1]).resolve(); ccs = sys.argv[2:] or ['gcc']
spec = importlib.util.spec_from_file_location('s', str(sub / 'solution.py')); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
z = np.load(sub / 'weights.npz'); csrc = sorted(str(sub / f) for f in os.listdir(sub) if f.endswith('.c'))
def test(path):
    l = C.CDLL(str(path)); mod._init_lib(l); r = []
    for tag in mod._active_tags(z):
        e = mod._SideEng(l, z, tag); e.set_reg(mod._selftest_reg(e, tag)); e.reset()
        out = np.stack([e.step(x).copy() for x in z['ref_x']]); d = np.abs(out - z['ref_' + tag]); r.append(f'{tag}: max {d.max():.5f} mean {d.mean():.6f} rows>5e-3 {int((d.max(axis=-1) > 5e-3).sum())}')
    return ' | '.join(r)
print('shipped .so        ', test(sub / 'mgu16x_avx2.so'))
for cc in ccs:
    for name, fl in (('package flags', ['-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math']), ('no libmvec     ', ['-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-fno-tree-vectorize'])):
        so = Path(tempfile.mkdtemp()) / 'k.so'
        r = subprocess.run([cc] + fl + ['-shared', '-fPIC', '-o', str(so)] + csrc + ['-lm'], capture_output=True, timeout=300)
        if r.returncode != 0: print(f'{cc:7s} {name}: COMPILE ERROR', r.stderr.decode()[-200:].replace('\n', ' ')); continue
        print(f'{cc:7s} {name}:', test(so), flush=True)
