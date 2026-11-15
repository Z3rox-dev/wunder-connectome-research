"""package patch (python side only): age-dependent weights of the two large-tick networks.
Up to P_T0 rows since the last i0 quote change the pair keeps its packaged weights; from P_T0 to P_T1 the share of the SECOND network
falls linearly to P_OLD x its packaged share (the first network takes the rest); beyond P_T1 it stays there.
The kernel reads the per-regime model weight from the first four floats of every network's weight array at each step, so this costs nothing.
usage: mktaper.py SRC(zip or dir) OUTDIR T0 T1 OLD"""
import sys, os, zipfile, shutil
src, out, t0, t1, old = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
shutil.rmtree(out, ignore_errors=True)
if os.path.isdir(src): shutil.copytree(src, out)
else: os.makedirs(out); zipfile.ZipFile(src).extractall(out)
p = os.path.join(out, 'solution.py'); s = open(p).read()
a = 'NF = 112\nWARM = 99\n'; assert s.count(a) == 1
s = s.replace(a, a + f'P_T0 = {t0!r}; P_T1 = {t1!r}; P_OLD = {old!r}      # large-tick pair: share of the second network by rows since the last i0 quote change\n')
b = "        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None\n\n    def set_reg(self, r):\n"; assert s.count(b) == 1
s = s.replace(b, "        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None\n        self.ptap = (tag == \"b\" and self.mg is None and self.wl is not None and self.wl.nm == 2)\n        self.page = -1.0\n        if self.ptap:\n            self.w0b = float(self.wl.Wf[0][3]); self.w1b = float(self.wl.Wf[1][3])\n            self.ptap = self.w0b > 1e-6 and self.w1b > 1e-6\n\n    def set_reg(self, r):\n")
c = "    def reset(self):\n        if self.mg is not None: self.mg.reset()\n        if self.wl is not None: self.wl.reset()\n"; assert s.count(c) == 1
s = s.replace(c, c + "        self.page = -1.0\n        if self.ptap:\n            self.wl.Wf[0][3] = self.w0b; self.wl.Wf[1][3] = self.w1b\n")
d = "        if self.wl is not None:\n            return self.wl.step(x)\n        return self.mg.step(x)\n"; assert s.count(d) == 1
s = s.replace(d, "        if self.wl is not None:\n            if self.ptap:\n                a = 0.0 if x[110] < -5.0 else self.page + 1.0\n                self.page = a\n                if a <= P_T0: w1 = self.w1b\n                elif a >= P_T1: w1 = self.w1b * P_OLD\n                else: w1 = self.w1b * (1.0 + (P_OLD - 1.0) * (a - P_T0) / (P_T1 - P_T0))\n                self.wl.Wf[1][3] = w1; self.wl.Wf[0][3] = self.w0b + (self.w1b - w1)\n            return self.wl.step(x)\n        return self.mg.step(x)\n")
open(p, 'w').write(s); print('patched', p)
