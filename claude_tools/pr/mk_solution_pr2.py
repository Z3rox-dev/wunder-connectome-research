"""Derive solution_pr2.py from solution_pr.py (state-dependent r3 readout): adds a state router between regime-3 nets.
pr_mw[s] = regime-3 pool weights of the nets of engine B for state s (0 train-like, 1 valid-like).  A net used by some state but not by the current one keeps running on a
negligible weight (pr_eps) until the last net stage (pr_nk stages), then its weight is set to 0 and the kernel skips it.  The pool weight of regime r is float index r of every
net blob and the kernel re-reads it on every row, so nothing changes in the kernel.  Any failure restores the weights stored in the package (standby net off).
usage: mk_solution_pr2.py solution_pr.py solution_pr2.py"""
import sys, hashlib
src = open(sys.argv[1]).read(); assert hashlib.md5(src.encode()).hexdigest() == '4291b2cc6de484a57cdb4288a2a14b7b'
def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (old[:70], s.count(old)); return s.replace(old, new)
s = src
s = rep(s, '''        self._pr = None
        self._pr_on = False
        self._pr_log = None
''', '''        self._pr = None
        self._pr_on = False
        self._pr_log = None
        self._pr_mw = None
''')
s = rep(s, '''                self._pr_def = [float(W[7]) for W in self.B.wl.Wf]
''', '''                self._pr_def = [float(W[7]) for W in self.B.wl.Wf]
                self._pr_mwdef = [float(W[3]) for W in self.B.wl.Wf]
                self._pr_eps = 1e-6
                self._pr_nk = len(ns)
                if "pr_mw" in z:
                    mw = np.ascontiguousarray(z["pr_mw"], dtype=np.float64)
                    if mw.ndim == 2 and mw.shape[0] == 2 and mw.shape[1] == len(self.B.wl.Wf) and np.isfinite(mw).all():
                        if "pr_eps" in z:
                            self._pr_eps = float(np.asarray(z["pr_eps"]).ravel()[0])
                        if "pr_nk" in z:
                            self._pr_nk = int(np.asarray(z["pr_nk"]).ravel()[0])
                        self._pr_mw = mw
''')
s = rep(s, '''        except Exception:
            self._pr = None

    def _start(self):''', '''        except Exception:
            self._pr = None
            self._pr_mw = None

    def _start(self):''')
s = rep(s, '''            for W, d in zip(self.B.wl.Wf, self._pr_def):
                W[7] = d
        except Exception:
            pass
''', '''            for W, d in zip(self.B.wl.Wf, self._pr_def):
                W[7] = d
            if self._pr_mw is not None:
                for W, d in zip(self.B.wl.Wf, self._pr_mwdef):
                    W[3] = d
        except Exception:
            pass

    def _pr_setmw(self, s, final):
        # regime-3 pool weights for state s (None = not decided yet: the package's own weights); a net that some state uses but the current one
        # does not keeps running on a negligible weight until the last net stage (final), then it gets 0 and the kernel skips it
        mw = self._pr_mw
        for i, W in enumerate(self.B.wl.Wf):
            t = self._pr_mwdef[i] if s is None else float(mw[s, i])
            if t <= 0.0 and not final and (mw[0, i] > 0.0 or mw[1, i] > 0.0):
                t = self._pr_eps
            W[3] = t
''')
s = rep(s, '''                self._pk = 0
                self._pr_on = True
        except Exception:
            self._pr_on = False
''', '''                self._pk = 0
                self._pr_on = True
                if self._pr_mw is not None:
                    self._pr_setmw(None, False)
        except Exception:
            self._pr_on = False
            self._pr_restore()
''')
s = rep(s, '''        if math.isfinite(lg):
            w = pr["ro"][1] if lg >= pr["lthr"] else pr["ro"][0]
            for W in self.B.wl.Wf:
                W[7] = w
            if self._pr_log is not None:
                self._pr_log.append((self.seq, n, lg, w))
        self._pk = k + 1
''', '''        if math.isfinite(lg):
            st = 1 if lg >= pr["lthr"] else 0
            w = pr["ro"][st]
            for W in self.B.wl.Wf:
                W[7] = w
            if self._pr_mw is not None and k < self._pr_nk:
                self._pr_setmw(st, k >= self._pr_nk - 1)
            if self._pr_log is not None:
                self._pr_log.append((self.seq, n, lg, w))
        elif self._pr_mw is not None and k == self._pr_nk - 1:
            self._pr_setmw(None, True)
        self._pk = k + 1
''')
open(sys.argv[2], 'w').write(s); print('written', sys.argv[2], hashlib.md5(s.encode()).hexdigest())
