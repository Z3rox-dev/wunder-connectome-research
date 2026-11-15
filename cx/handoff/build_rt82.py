"""RT82 (2026-11-07): generic A list  --A CK:w0,w1,w2 [CK:w0,w1,w2 ...]  (per-regime blend weights, each regime sums to 1; packed scale = n*w).
RT80/RT81 (2026-11-06): RT70a weights + hybrid int8 kernel (int8 input/recurrent matrices, fp16 head+encoders).
Usage: build_rt8x.py OUTDIR [--a3 CK_A_TK15E] [--b4 CK_B]   (a3: 3rd A model, weights r0 .325/.35/.325, r1 .25/.5/.25, r2 .2/.6/.2; b4: 4th B model, equal weights)"""
import sys, os, io, zipfile, subprocess, importlib.util, ctypes as C, numpy as np
sys.path.insert(0, '/workspace/cx'); import make_csub6_tkspr as M
HERE = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[1:]; out = a[0]; a3 = a[a.index('--a3') + 1] if '--a3' in a else None; b4 = a[a.index('--b4') + 1] if '--b4' in a else None
os.makedirs(out, exist_ok=True)
zf = zipfile.ZipFile('/workspace/submission_RT70a_spr_regw.zip'); z = dict(np.load(io.BytesIO(zf.read('weights.npz'))))
sol_src = zf.read('solution.py').decode()
old = "                if _selftest(l, z):\n                    lib = l; break"
new = "                if _selftest(l, z):\n                    lib = l; break\n                if hasattr(l, 'mg_q8_reset'): l.mg_q8_reset()"
assert old in sol_src; sol_src = sol_src.replace(old, new)
old2 = "            if not _selftest(l, z):\n                raise RuntimeError(\"C kernel self-test failed\")\n            lib = l"
new2 = old2 + "\n        if hasattr(lib, 'mg_q8_reset'): lib.mg_q8_reset()      # int8 weight cache is keyed by pointer: drop the self-test engines' entries"
assert old2 in sol_src; sol_src = sol_src.replace(old2, new2)
open(os.path.join(out, 'solution.py'), 'w').write(sol_src)
src = open(os.path.join(HERE, 'mgu16x_q8.c')).read(); open(os.path.join(out, 'mgu16x.c'), 'w').write(src)
subprocess.run(['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', os.path.join(out, 'mgu16x_avx2.so'), os.path.join(out, 'mgu16x.c'), '-lm'], check=True)
if '--A' in a:
    i0 = a.index('--A') + 1; specs = []
    while i0 < len(a) and not a[i0].startswith('--'): specs.append(a[i0]); i0 += 1
    cks = [sp.split(':')[0] for sp in specs]; Wl = [[float(v) for v in sp.split(':')[1].split(',')] for sp in specs]; n = len(cks)
    for q in range(3): assert abs(sum(w[q] for w in Wl) - 1) < 1e-6, ('regime weights must sum to 1', q)
    P = [M.pack16x_tk(cks[i], False, [n * Wl[i][0], n * Wl[i][1], n * Wl[i][2], 1.0]) for i in range(n)]
    for k in [k for k in z if k.startswith('a_')]: z.pop(k)
    z['a_dims'] = np.array([d for _, d, _, _, _, _ in P], np.int32)
    for i, ((Fp, Hp), _, m10_r, m10s, hwr, hbr) in enumerate(P):
        z['a_f%d' % i] = Fp; z['a_h%d' % i] = Hp
        if m10_r is not None: z['a_m10_%d' % i] = m10_r
        if m10s is not None: z['a_m10s_%d' % i] = m10s
        assert hwr is None and hbr is None
    print('A models', cks, Wl)
if a3:
    W = {0: [.325, .25, .2], 1: [.35, .5, .6], 2: [.325, .25, .2]}
    cks = ['/workspace/cx/runs/PARF2TK15E_s96.pt', '/workspace/cx/runs/PARF2TK25_s197.pt', a3]
    P = [M.pack16x_tk(cks[i], False, [3 * W[i][0], 3 * W[i][1], 3 * W[i][2], 1.0]) for i in range(3)]
    for k in [k for k in z if k.startswith('a_')]: z.pop(k)
    z['a_dims'] = np.array([d for _, d, _, _, _, _ in P], np.int32)
    for i, ((Fp, Hp), _, m10_r, m10s, hwr, hbr) in enumerate(P):
        z['a_f%d' % i] = Fp; z['a_h%d' % i] = Hp
        if m10_r is not None: z['a_m10_%d' % i] = m10_r
        if m10s is not None: z['a_m10s_%d' % i] = m10s
        assert hwr is None and hbr is None
if b4:
    (Fp, Hp), d, m10_r, m10s, hwr, hbr = M.pack16x_tk(b4, True)
    assert m10_r is None and m10s is None and hwr is None
    n = len(z['b_dims']); z['b_f%d' % n] = Fp; z['b_h%d' % n] = Hp; z['b_dims'] = np.concatenate([z['b_dims'], np.array([d], np.int32)])
if '--Bswap' in a:      # --Bswap IDX:CK [IDX:CK ...]: replace B model IDX (RT70a: 0 QBRF2TK15E_s96, 1 QBRF2TK25_s197, 2 LX_s96FTK15E)
    i0 = a.index('--Bswap') + 1
    while i0 < len(a) and not a[i0].startswith('--'):
        j, ck = a[i0].split(':', 1); j = int(j); i0 += 1
        (Fp, Hp), d, m10_r, m10s, hwr, hbr = M.pack16x_tk(ck, True)
        assert m10_r is None and m10s is None and hwr is None and list(d) == z['b_dims'][j].tolist(), (d, z['b_dims'][j])
        z['b_f%d' % j] = Fp; z['b_h%d' % j] = Hp; print('B swap', j, ck)
spec = importlib.util.spec_from_file_location('sol', os.path.join(out, 'solution.py')); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
lib = C.CDLL(os.path.join(out, 'mgu16x_avx2.so')); lib.mg_step.restype = None
for tag in 'ab':
    e = sol._Eng(lib, z, tag); z['ref_' + tag] = np.stack([e.step(x).copy() for x in z['ref_x']]).astype(np.float32); lib.mg_q8_reset()
np.savez(os.path.join(out, 'weights.npz'), **z)
print('a_dims', z['a_dims'].tolist(), 'b_dims', z['b_dims'].tolist(), 'selftest', sol._selftest(lib, dict(np.load(os.path.join(out, 'weights.npz')))))
