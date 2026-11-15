"""make_csub8 + SUB-MARKET ROUTING inside the large tick (mgu16l kernel, minGRU and LRU models). Set A = small-tick regimes, set B = large tick,
set C = large-tick sequences of sub-market c1 (classified at row 2000 from first-2000-row statistics -> PCA -> nearest k-means centre,
runs/c1_probe.npz, as in make_csub6_probe). A, B and C run on the 99 warm-up rows; large-tick sequences keep B and C until row 2000
(predictions from B), then continue with C if c1, else with B.
usage: python make_csub9.py <out_dir> --a ck1 ck2 --b ck3 ck4 ck5 --c ck6 ck7"""
import sys, os, shutil, zipfile, numpy as np
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from pack_lru import pack16l, CMinGRU16L

SOL = r'''"""Alfa Connectome submission: regime-routed averages of streaming minGRU networks, evaluated row by row by a small C kernel
(AVX2/F16C, half-precision weights) through ctypes. Two model sets (small-tick regimes / large-tick regime) both run on the 99 warm-up
rows; a logistic classifier on warm-up statistics picks the regime; large-tick sequences also run a third set (sub-market c1) up to row 2000,
where a nearest-centre classifier on first-2000-row statistics picks the large-tick set for the rest of the sequence.
Every engine is self-tested against stored reference outputs (shipped .so, else a runtime gcc build)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes as C, subprocess, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NF = 112
WARM = 99


def _sbuf(h):
    d, H, L, nb, U, E, S, SS, HI, SX, T = [int(v) for v in h]
    return NF + 1 + 44 + L * H * (2 if T else 1) + 2 * SX * NF + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (d + 400) + 2 * SX * NF + 32


class _Eng:
    def __init__(self, lib, z, tag):
        dims = z[tag + "_dims"].astype(np.int32); self.nm = len(dims)
        self.hdr = np.ascontiguousarray(dims.ravel()); P = C.POINTER(C.c_float); PH = C.POINTER(C.c_uint16)
        self.S = [np.zeros(_sbuf(h), np.float32) for h in dims]
        self.Sp = (P * self.nm)(*[s.ctypes.data_as(P) for s in self.S]); self.hp = self.hdr.ctypes.data_as(C.POINTER(C.c_int))
        self.Wf = [np.ascontiguousarray(z["%s_f%d" % (tag, i)]) for i in range(self.nm)]; self.Wh = [np.ascontiguousarray(z["%s_h%d" % (tag, i)]) for i in range(self.nm)]
        self.Wfp = (P * self.nm)(*[w.ctypes.data_as(P) for w in self.Wf]); self.Whp = (PH * self.nm)(*[w.ctypes.data_as(PH) for w in self.Wh])
        self.out = np.zeros(2, np.float32); self.op = self.out.ctypes.data_as(P); self.xb = np.zeros(NF, np.float32); self.xp = self.xb.ctypes.data_as(P)
        self.f = lib.mg_step; self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op); self.reset()

    def reset(self):
        for s in self.S:
            s[:] = 0.0; s[NF] = 1.0

    def step(self, x):
        self.xb[:] = x; self.f(*self.args); return self.out


def _flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except Exception:
        pass
    return set()


def _selftest(lib, z):
    try:
        for tag in ("a", "b", "c"):
            e = _Eng(lib, z, tag); out = np.stack([e.step(x).copy() for x in z["ref_x"]])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < 5e-3):
                return False
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="mgx_"); lib = None
        cands = [HERE / "mgu16l_avx2.so"]
        for so in cands:
            try:
                l = C.CDLL(str(so)); l.mg_step.restype = None
                if _selftest(l, z):
                    lib = l; break
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16l.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16l.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); l.mg_step.restype = None
            if not _selftest(l, z):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        self.A = _Eng(lib, z, "a"); self.B = _Eng(lib, z, "b"); self.C = _Eng(lib, z, "c")
        self.c1 = {k: z["c1_" + k].astype(np.float64) for k in ("mu", "sd", "pmean", "pcomp", "cent")}; self.T = int(z["c1_T"]); self.ci = int(z["c1_idx"]); self.buf0 = np.zeros((self.T, 104), np.float64)
        self.mu = z["clf_mu"].astype(np.float64); self.sd = z["clf_sd"].astype(np.float64); self.cw = z["clf_coef"].astype(np.float64); self.cb = z["clf_b"].astype(np.float64)
        self.seq = None

    def _start(self):
        self.A.reset(); self.B.reset(); self.C.reset(); self.route = None; self.n = 0; self.prev = None; self.k = 0; self.sub = None
        self.s1 = np.zeros(NF); self.s2 = np.zeros(NF); self.sad = np.zeros(NF); self.sch = np.zeros(NF)

    def _decide(self):
        n = max(self.n, 1); nd = max(self.n - 1, 1); m = self.s1 / n; v = np.maximum(self.s2 / n - m * m, 0.0)
        f = np.concatenate([m, np.sqrt(v), self.sad / nd, self.sch / nd]); lg = ((f - self.mu) / self.sd) @ self.cw.T + self.cb
        return bool(np.isfinite(lg).all() and int(np.argmax(lg)) == 3)        # True -> large-tick set B

    def _probe(self):
        x = self.buf0; d = np.diff(x, axis=0); f = np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
        zz = ((f - self.c1["mu"]) / self.c1["sd"] - self.c1["pmean"]) @ self.c1["pcomp"].T
        return bool(np.isfinite(zz).all() and int(np.argmin(((zz[None] - self.c1["cent"]) ** 2).sum(-1))) == self.ci)

    def predict(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self._start()
        x = data_point.state
        if self.route is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            if self.k < self.T: self.buf0[self.k] = np.asarray(x, np.float64)[:104]
            self.k += 1
            ya = self.A.step(x); yb = self.B.step(x); self.C.step(x)
            if self.n >= WARM or data_point.need_prediction:
                self.route = self._decide()
            if not data_point.need_prediction:
                return None
            return (yb if self.route else ya).copy()
        if not self.route:
            y = self.A.step(x)
            return y.copy() if data_point.need_prediction else None
        if self.sub is None:
            self.buf0[self.k] = np.asarray(x, np.float64)[:104]; self.k += 1
            yb = self.B.step(x); self.C.step(x)
            if self.k >= self.T:
                self.sub = self._probe()
            return yb.copy() if data_point.need_prediction else None
        y = (self.C if self.sub else self.B).step(x)
        return y.copy() if data_point.need_prediction else None
'''


def main():
    a = sys.argv[1:]; out = a[0]; ia = a.index('--a'); ib = a.index('--b'); ic = a.index('--c'); cka = a[ia + 1:ib]; ckb = a[ib + 1:ic]; ckc = a[ic + 1:]
    os.makedirs(out, exist_ok=True)
    PA = [pack16l(c) for c in cka]; PB = [pack16l(c) for c in ckb]; PC = [pack16l(c) for c in ckc]
    z = {}
    for tag, P in (('a', PA), ('b', PB), ('c', PC)):
        z[tag + '_dims'] = np.array([d for _, d in P], np.int32)
        for i, ((Fp, Hp), _) in enumerate(P): z[f'{tag}_f{i}'] = Fp; z[f'{tag}_h{i}'] = Hp
    X = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(X[3][:300], np.float32)
    for tag, P in (('a', PA), ('b', PB), ('c', PC)):
        e = CMinGRU16L('/workspace/cx/cmg/mgu16l_avx2.so', P); e.reset(); z['ref_' + tag] = np.stack([e.step(x).copy() for x in xs])
    z['ref_x'] = xs
    c = np.load('/workspace/cx/runs/regime_clf.npz'); z.update(clf_mu=c['mu'], clf_sd=c['sd'], clf_coef=c['coef'], clf_b=c['b'])
    pf = os.environ.get('C1_PROBE', '/workspace/cx/runs/c1_probe.npz'); p = np.load(pf); z.update({'c1_' + k: p[k] for k in ('mu', 'sd', 'pmean', 'pcomp', 'cent')})
    z.update(c1_idx=np.array(int(p['idx']) if 'idx' in p else 1), c1_T=np.array(int(p['T']) if 'T' in p else 2000))
    np.savez(os.path.join(out, 'weights.npz'), **z)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    for f in ('mgu16l_avx2.so', 'mgu16l.c'): shutil.copy(f'/workspace/cx/cmg/{f}', os.path.join(out, f))
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in ('solution.py', 'weights.npz', 'mgu16l_avx2.so', 'mgu16l.c'): zf.write(os.path.join(out, f), f)
    print('zip MB %.2f' % (os.path.getsize(out.rstrip('/') + '.zip') / 1e6))


if __name__ == '__main__':
    main()
