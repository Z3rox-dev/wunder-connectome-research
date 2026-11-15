"""RT85 (2026-11-10): build_rt82.py + EXACT volume decode for checkpoints trained with CX_QTD=1 (common.UnmixQ, runs/qtd.pt).
Kernel mgu16x_q9.c (unmixq), solution patched: (1) the regime-dependent decode tables are written into the float blob by _Eng.set_reg, (2) the warm-up rows are buffered and
replayed through the routed engine once the regime is known (same outputs as before for the old models: only the read-out tables depend on the regime).
Usage: build_rt85.py OUTDIR --A CK:w0,w1,w2 [CK:w0,w1,w2 ...] [--Bswap IDX:CK ...]"""
import sys, os, io, zipfile, subprocess, importlib.util, tempfile, ctypes as C, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); import make_csub6_tkspr as M
HERE = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[1:]; out = a[0]; os.makedirs(out, exist_ok=True)
zf = zipfile.ZipFile('/workspace/submission_RT70a_spr_regw.zip'); z = dict(np.load(io.BytesIO(zf.read('weights.npz'))))
sol_src = zf.read('solution.py').decode()
def rep(old, new):
    global sol_src
    assert sol_src.count(old) == 1, old[:60]; sol_src = sol_src.replace(old, new)
rep("                if _selftest(l, z):\n                    lib = l; break", "                if _selftest(l, z):\n                    lib = l; break\n                if hasattr(l, 'mg_q8_reset'): l.mg_q8_reset()")
old2 = "            if not _selftest(l, z):\n                raise RuntimeError(\"C kernel self-test failed\")\n            lib = l"
rep(old2, old2 + "\n        if hasattr(lib, 'mg_q8_reset'): lib.mg_q8_reset()      # int8 weight cache is keyed by pointer: drop the self-test engines' entries")
# (1) exact-decode tables per regime
old3 = '        self.sw = np.ascontiguousarray(z["sw"], np.float32) if "sw" in z else None\n'
rep(old3, old3 + '        self.qtd = [(int(i), 112 + int(dims[int(i)][9])) for i in z[tag + "_qtd"]] if (tag + "_qtd") in z else []      # models with the exact volume decode: (index, offset of the decode section)\n'
                 '        if self.qtd: self.qcs = np.ascontiguousarray(z["qtd_cs"], np.float32); self.qms = np.ascontiguousarray(z["qtd_ms"], np.float32)\n')
old4 = '        self.reg = r; self.last_st = -1\n'
rep(old4, old4 + '        for i, o in self.qtd:      # quantile map (cum, slopes) and source centres / scales of regime r, per volume block\n'
                 '            w = self.Wf[i]\n'
                 '            for b in range(4):\n'
                 '                p = o + b * 357 + 4; w[p:p + 199] = self.qcs[r]; w[p + 320:p + 353] = self.qms[r, b]\n')
# (2) buffer the warm-up rows, replay them through the routed engine when the regime is known
rep('        self.A.reset(); self.B.reset(); self.route = None; self.n = 0; self.prev = None\n', '        self.A.reset(); self.B.reset(); self.route = None; self.n = 0; self.prev = None; self.buf = []\n')
rep('            if self.n >= WARM or data_point.need_prediction:\n                self.route = self._decide()\n            ya = self.A.step(x); yb = self.B.step(x)\n            if not data_point.need_prediction:\n                return None\n            return (yb if self.route else ya).copy()\n',
    '            if self.n >= WARM or data_point.need_prediction:\n                self.route = self._decide()\n            self.buf.append(np.array(x, dtype=np.float32))\n            if self.route is None:\n                return None\n'
    '            eng = self.B if self.route else self.A\n            for xb in self.buf:\n                y = eng.step(xb)\n            self.buf = []\n            return y.copy() if data_point.need_prediction else None\n')
open(os.path.join(out, 'solution.py'), 'w').write(sol_src)
src = open(os.path.join(HERE, 'mgu16x_q9.c')).read(); open(os.path.join(out, 'mgu16x.c'), 'w').write(src)
subprocess.run(['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC', '-o', os.path.join(out, 'mgu16x_avx2.so'), os.path.join(out, 'mgu16x.c'), '-lm'], check=True)

QT = {}
def qtables():
    if not QT:
        q = torch.load('/workspace/cx/runs/qtd.pt'); sl = torch.exp(q['L'].double()); cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)
        A = q['A'].double(); sc = torch.maximum(q['iqr'], 2 * q['dsc']).double(); dsc = q['dsc'].double()
        cumc = cum - cum[:, 49:50]                                              # origin at the centre bin: keeps float32 precision in the body bins
        medc = q['med'].double() - cum[:, 49][:, None, None] * A.sum(1)[None]   # n = u @ A  ->  shifting u by c shifts source r by c * sum_c A[c, r]
        QT.update(sl=sl, cumc=cumc, A=A, medc=medc, sc=sc, dsc=dsc, cs=torch.cat([cumc, sl], 1).float().numpy(), ms=torch.cat([medc, sc, dsc], 2).float().numpy())
    return QT
def is_qtd(ck): return bool(ck['cfg'].get('qtd')) or (ck['cfg'].get('unmix') == 1 and 'feat.um.W0' not in ck['sd'])
def pack_any(path, is_b, scale):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    if not is_qtd(ck): return M.pack16x_tk(path, is_b, scale), False
    t = qtables(); sd = dict(ck['sd'])
    for i in range(4): sd.update({f'feat.um.cum{i}': t['cumc'][0], f'feat.um.sl{i}': t['sl'][0], f'feat.um.W{i}': t['A'][i], f'feat.um.mu{i}': t['medc'][0, i], f'feat.um.sd{i}': t['sc'][0, i], f'feat.um.dsd{i}': t['dsc'][0, i]})
    ck2 = dict(ck); ck2['sd'] = sd; ck2['cfg'] = {k: v for k, v in ck['cfg'].items() if k != 'qtd'}
    tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path)); torch.save(ck2, tmp); res = M.pack16x_tk(tmp, is_b, scale); os.remove(tmp)
    (Fp, Hp), dims = res[0], res[1]; Fp = Fp.copy(); SX = int(dims[9])
    for b in range(4):
        p = 112 + SX + b * 357; assert int(Fp[p]) == (22, 33, 74, 85)[b] and int(Fp[p + 1]) == 80, (Fp[p], Fp[p + 1]); Fp[p + 1] = 0.0      # K = 0 marks the exact decode for the kernel
        assert np.allclose(Fp[p + 4:p + 203], t['cs'][0]) and np.allclose(Fp[p + 324:p + 357], t['ms'][0, b])
    return ((Fp, Hp),) + tuple(res[1:]), True

if '--A' in a:
    i0 = a.index('--A') + 1; specs = []
    while i0 < len(a) and not a[i0].startswith('--'): specs.append(a[i0]); i0 += 1
    cks = [sp.split(':')[0] for sp in specs]; Wl = [[float(v) for v in sp.split(':')[1].split(',')] for sp in specs]; n = len(cks)
    for q in range(3): assert abs(sum(w[q] for w in Wl) - 1) < 1e-6, ('regime weights must sum to 1', q)
    PQ = [pack_any(cks[i], False, [n * Wl[i][0], n * Wl[i][1], n * Wl[i][2], 1.0]) for i in range(n)]; P = [p for p, _ in PQ]; qi = [i for i, (_, q) in enumerate(PQ) if q]
    for k in [k for k in z if k.startswith('a_')]: z.pop(k)
    z['a_dims'] = np.array([d for _, d, _, _, _, _ in P], np.int32)
    for i, ((Fp, Hp), _, m10_r, m10s, hwr, hbr) in enumerate(P):
        z['a_f%d' % i] = Fp; z['a_h%d' % i] = Hp
        if m10_r is not None: z['a_m10_%d' % i] = m10_r
        if m10s is not None: z['a_m10s_%d' % i] = m10s
        assert hwr is None and hbr is None
    if qi: z['a_qtd'] = np.array(qi, np.int32); z['qtd_cs'] = qtables()['cs']; z['qtd_ms'] = qtables()['ms']
    print('A models', cks, Wl, 'exact decode:', qi)
if '--Bswap' in a:      # --Bswap IDX:CK [IDX:CK ...]: replace B model IDX (RT70a: 0 QBRF2TK15E_s96, 1 QBRF2TK25_s197, 2 LX_s96FTK15E); old front-end only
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
