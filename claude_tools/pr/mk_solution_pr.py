"""Derive solution_pr.py from the site-proven solution_fast_v2.py: adds a per-sequence, state-dependent readout weight (w15) for regime 3.
The state is estimated from the rows of the CURRENT sequence only (summary statistics of its first 99 / 400 / 1000 / 3000 rows, one logistic regression per stage);
any failure falls back to the readout stored in the weights.  No kernel change: the weight sits at float index 7 of every regime-3 net blob (b_wf<i>[4 + reg])."""
import sys, hashlib
src = open(sys.argv[1]).read(); assert hashlib.md5(src.encode()).hexdigest() == '5293f0b40be5af22d6251b2c7df11f3b'
def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (old[:60], s.count(old)); return s.replace(old, new)
# 1. init: load the classifier
old = '        self._decide_fn = getattr(lib, "wlob5_decide_reg", None)\n'
new = old + '''        self._pr = None
        self._pr_on = False
        self._pr_log = None
        try:
            if "pr_w" in z and self.B is not None and self.B.wl is not None:
                ns = [int(v) for v in np.asarray(z["pr_n"]).ravel()]
                thr = float(np.asarray(z["pr_thr"]).ravel()[0])
                self._pr = {
                    "n": ns,
                    "mu": np.ascontiguousarray(z["pr_mu"], dtype=np.float64),
                    "sd": np.ascontiguousarray(z["pr_sd"], dtype=np.float64),
                    "w": np.ascontiguousarray(z["pr_w"], dtype=np.float64),
                    "b": np.ascontiguousarray(z["pr_b"], dtype=np.float64).ravel(),
                    "ro": [float(v) for v in np.asarray(z["pr_ro"]).ravel()],
                    "lthr": math.log(thr / (1.0 - thr)),
                }
                self._pbuf = np.empty((ns[-1], NF), dtype=np.float32)
                self._pr_def = [float(W[7]) for W in self.B.wl.Wf]
                self._pn = 0
                self._pk = 0
        except Exception:
            self._pr = None
'''
src = rep(src, old, new)
# 2. per-sequence start + helpers
old = '''    def _start(self):
        self.eng = None
        self.n = 0
'''
new = '''    def _start(self):
        self.eng = None
        self.n = 0
        if self._pr is not None:
            self._pr_on = False
            self._pr_restore()

    def _pr_restore(self):
        try:
            for W, d in zip(self.B.wl.Wf, self._pr_def):
                W[7] = d
        except Exception:
            pass

    def _pr_begin(self):
        # regime 3 only: keep the first rows of this sequence for the staged state estimate
        try:
            if self.eng is self.B and self.n <= self._pbuf.shape[0]:
                self._pbuf[:self.n] = self._wbuf[:self.n]
                self._pn = self.n
                self._pk = 0
                self._pr_on = True
        except Exception:
            self._pr_on = False

    def _pr_update(self):
        pr = self._pr
        k = self._pk
        n = pr["n"][k]
        with np.errstate(all="ignore"):
            xb = np.nan_to_num(self._pbuf[:n].astype(np.float16).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            m = xb.mean(axis=0)
            v = np.maximum((xb * xb).mean(axis=0) - m * m, 0.0)
            dd = np.abs(xb[1:] - xb[:-1])
            f = np.concatenate([m, np.sqrt(v), dd.sum(axis=0) / (n - 1), (dd > 1e-6).sum(axis=0) / (n - 1)])
            lg = float(((f - pr["mu"][k]) / pr["sd"][k]) @ pr["w"][k] + pr["b"][k])
        if math.isfinite(lg):
            w = pr["ro"][1] if lg >= pr["lthr"] else pr["ro"][0]
            for W in self.B.wl.Wf:
                W[7] = w
            if self._pr_log is not None:
                self._pr_log.append((self.seq, n, lg, w))
        self._pk = k + 1

    def _pr_row(self, state):
        try:
            pr = self._pr
            if self._pk < len(pr["n"]) and self._pn >= pr["n"][self._pk]:
                self._pr_update()
            if self._pn < self._pbuf.shape[0]:
                self._pbuf[self._pn] = state
                self._pn += 1
            elif self._pk >= len(pr["n"]):
                self._pr_on = False
        except Exception:
            self._pr_on = False
            self._pr_restore()
'''
src = rep(src, old, new)
# 3. predict: hook after the decision and on every later row
old = '''            self.eng = self._decide()
            y = self.eng.step_batch(self._wbuf[:self.n], bool(data_point.need_prediction))
'''
new = '''            self.eng = self._decide()
            if self._pr is not None:
                self._pr_begin()
            y = self.eng.step_batch(self._wbuf[:self.n], bool(data_point.need_prediction))
'''
src = rep(src, old, new)
old = '''        eng = self.eng
        if data_point.need_prediction:
            if eng._use_ctx:
'''
new = '''        eng = self.eng
        if self._pr_on:
            self._pr_row(data_point.state)
        if data_point.need_prediction:
            if eng._use_ctx:
'''
src = rep(src, old, new)
assert 'import math' in src or '\nimport math' in src or 'math' in src.split('class _MGEng')[0], 'math import missing'
open(sys.argv[2], 'w').write(src); print('written', sys.argv[2], hashlib.md5(src.encode()).hexdigest())
