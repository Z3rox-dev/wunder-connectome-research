"""make_csub6 + DEFERRED BATCHED evaluation (mgu16k kernel): rows that need no prediction are buffered and evaluated together
when the next scored row arrives (minGRU gates depend only on the current input, so k buffered rows run as blocked GEMMs; exact up to
float summation order, max |diff| ~6e-7). The regime is decided before any network runs, so warm-up rows run one set only.
usage: python make_csub7.py <out_dir> --a ck1 ck2 ck3 --b ck4 ck5 ck6"""
import sys, os, shutil, zipfile, numpy as np
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/cmg')
from pack import pack16x, CMinGRU16X

SOL = r'''"""Alfa Connectome submission: regime-routed averages of streaming minGRU networks, evaluated row by row by a small C kernel
(AVX2/F16C, half-precision weights) through ctypes. A logistic classifier on warm-up statistics picks the regime and the sequence
runs the matching model set (small-tick regimes / large-tick regime). Rows that need no prediction are buffered and evaluated in one
batched call when the next prediction is required (exact: the minGRU gates depend only on the current input).
Every engine is self-tested against stored reference outputs (shipped .so, else a runtime gcc build); the batched path has its own
self-test and falls back to row-by-row evaluation if it fails."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes as C, subprocess, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NF = 112
WARM = 99
KB = 256
CUTS = (0, 1, 5, 6, 37, 99, 100, 101, 180, 299)


def _sbuf(h):
    d, H, L, nb, U, E, S, SS, HI, SX = [int(v) for v in h]
    return NF + 1 + 44 + L * H + 2 * SX * NF + 2 * NF + 176 + 6 * max(d, H) + 2 * nb + max(2 * E + 16, 4 * SS + 48, 6 * SS + 16 + 2 * HI + 32) + (d + 400) + 2 * SX * NF + 32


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
        self.g = getattr(lib, "mg_stepk", None)
        if self.g is not None:
            self.g.restype = C.c_int

    def reset(self):
        for s in self.S:
            s[:] = 0.0; s[NF] = 1.0

    def step(self, x):
        self.xb[:] = x; self.f(*self.args); return self.out

    def run(self, buf, bp, k, head):
        if self.g is None or self.g(self.nm, self.hp, self.Wfp, self.Whp, self.Sp, bp, k, int(head), self.op) != 0:
            for i in range(k):
                self.step(buf[i])
        return self.out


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
        for tag in ("a", "b"):
            e = _Eng(lib, z, tag); out = np.stack([e.step(x).copy() for x in z["ref_x"]])
            if not (np.isfinite(out).all() and np.abs(out - z["ref_" + tag]).max() < 5e-3):
                return False
        return True
    except Exception:
        return False


def _selftest_k(lib, z):
    try:
        xs = z["ref_x"]; buf = np.zeros((KB, NF), np.float32); bp = buf.ctypes.data_as(C.POINTER(C.c_float))
        for tag in ("a", "b"):
            e = _Eng(lib, z, tag); s0 = 0
            if e.g is None:
                return False
            for i in CUTS:
                k = i + 1 - s0; buf[:k] = xs[s0:i + 1]
                if e.g(e.nm, e.hp, e.Wfp, e.Whp, e.Sp, bp, k, 1, e.op) != 0:
                    return False
                if not (np.isfinite(e.out).all() and np.abs(e.out - z["ref_" + tag][i]).max() < 5e-3):
                    return False
                s0 = i + 1
        return True
    except Exception:
        return False


class PredictionModel:
    def __init__(self):
        z = np.load(HERE / "weights.npz"); self._tmp = tempfile.mkdtemp(prefix="mgx_"); lib = None
        cands = [HERE / "mgu16k_avx2.so"]
        for so in cands:
            try:
                l = C.CDLL(str(so)); l.mg_step.restype = None
                if _selftest(l, z):
                    lib = l; break
            except Exception:
                pass
        if lib is None:
            so = Path(self._tmp) / "mgu16k.so"
            subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", str(so), str(HERE / "mgu16k.c"), "-lm"], capture_output=True, timeout=180)
            l = C.CDLL(str(so)); l.mg_step.restype = None
            if not _selftest(l, z):
                raise RuntimeError("C kernel self-test failed")
            lib = l
        self.A = _Eng(lib, z, "a"); self.B = _Eng(lib, z, "b"); self.batched = _selftest_k(lib, z)
        self.buf = np.zeros((KB, NF), np.float32); self.bp = self.buf.ctypes.data_as(C.POINTER(C.c_float)); self.k = 0
        self.mu = z["clf_mu"].astype(np.float64); self.sd = z["clf_sd"].astype(np.float64); self.cw = z["clf_coef"].astype(np.float64); self.cb = z["clf_b"].astype(np.float64)
        self.seq = None

    def _start(self):
        self.A.reset(); self.B.reset(); self.route = None; self.n = 0; self.prev = None; self.k = 0; self.eng = None
        self.s1 = np.zeros(NF); self.s2 = np.zeros(NF); self.sad = np.zeros(NF); self.sch = np.zeros(NF)

    def _decide(self):
        n = max(self.n, 1); nd = max(self.n - 1, 1); m = self.s1 / n; v = np.maximum(self.s2 / n - m * m, 0.0)
        f = np.concatenate([m, np.sqrt(v), self.sad / nd, self.sch / nd]); lg = ((f - self.mu) / self.sd) @ self.cw.T + self.cb
        return bool(np.isfinite(lg).all() and int(np.argmax(lg)) == 3)        # True -> large-tick set B

    def predict(self, data_point):
        if not self.batched:
            return self._predict_rows(data_point)
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self._start()
        x = data_point.state
        if self.k == KB:                                   # buffer full (only possible after routing): evaluate without a head
            self.eng.run(self.buf, self.bp, self.k, False); self.k = 0
        self.buf[self.k] = x; self.k += 1
        if self.route is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            if self.n >= WARM or data_point.need_prediction or self.k == KB:
                self.route = self._decide(); self.eng = self.B if self.route else self.A
        if not data_point.need_prediction:
            return None
        y = self.eng.run(self.buf, self.bp, self.k, True); self.k = 0
        return y.copy()

    def _predict_rows(self, data_point):
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self._start()
        x = data_point.state
        if self.route is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            ya = self.A.step(x); yb = self.B.step(x)
            if self.n >= WARM or data_point.need_prediction:
                self.route = self._decide()
            if not data_point.need_prediction:
                return None
            return (yb if self.route else ya).copy()
        y = (self.B if self.route else self.A).step(x)
        return y.copy() if data_point.need_prediction else None
'''


def main():
    a = sys.argv[1:]; out = a[0]; ia = a.index('--a'); ib = a.index('--b'); cka = a[ia + 1:ib]; ckb = a[ib + 1:]
    os.makedirs(out, exist_ok=True)
    PA = [pack16x(c) for c in cka]; PB = [pack16x(c) for c in ckb]
    z = {}
    for tag, P in (('a', PA), ('b', PB)):
        z[tag + '_dims'] = np.array([d for _, d in P], np.int32)
        for i, ((Fp, Hp), _) in enumerate(P): z[f'{tag}_f{i}'] = Fp; z[f'{tag}_h{i}'] = Hp
    X = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(X[3][:300], np.float32)
    for tag, P in (('a', PA), ('b', PB)):
        e = CMinGRU16X('/workspace/cx/cmg/mgu16x_avx2.so', P); e.reset(); z['ref_' + tag] = np.stack([e.step(x).copy() for x in xs])
    z['ref_x'] = xs
    c = np.load('/workspace/cx/runs/regime_clf.npz'); z.update(clf_mu=c['mu'], clf_sd=c['sd'], clf_coef=c['coef'], clf_b=c['b'])
    np.savez(os.path.join(out, 'weights.npz'), **z)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    for f in ('mgu16k_avx2.so', 'mgu16k.c'): shutil.copy(f'/workspace/cx/cmg/{f}', os.path.join(out, f))
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in ('solution.py', 'weights.npz', 'mgu16k_avx2.so', 'mgu16k.c'): zf.write(os.path.join(out, f), f)
    print('zip MB %.2f' % (os.path.getsize(out.rstrip('/') + '.zip') / 1e6))


if __name__ == '__main__':
    main()
