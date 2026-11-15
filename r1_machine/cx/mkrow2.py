"""package patch (python side only): row-dependent rules by age = rows since the last i0 quote change.  Supersedes mkrow.py.
 large tick (side b, WL engine only):
  (1) pair taper   P_T0 P_T1 P_OLD : share of the SECOND network packaged value up to P_T0, linear to P_OLD x that at P_T1, constant beyond (first network takes the rest)
  (2) readout gate R_A0 R_A1 R_OLD : y/z readout mix (w15) of the FIRST network packaged value up to R_A0, linear to R_OLD at R_A1, constant beyond
  (3) amplitude    M_A0 M_A1 M_OLD : output factor 1 up to M_A0, linear to M_OLD at M_A1, constant beyond
 smallest tick:
  (4) partner mix  Q_W15           : y/z readout mix of the WL network that is gated into the minGRU pair on regime 0
The kernel reads model weight (Wf[m][reg]) and w15 (Wf[m][4 + reg]) from the head of the float weight array at every step, so nothing costs time.
The built-in self-test runs with every rule switched off (its reference rows were recorded without them).
usage: mkrow2.py SRC(zip or dir) OUTDIR  T0 T1 OLD  A0 A1 ROLD  M0 M1 MOLD  QW15      ('x' in the first slot of a rule leaves it out; QW15 'x' leaves rule 4 out)"""
import sys, os, zipfile, shutil
src, out = sys.argv[1], sys.argv[2]; tp = sys.argv[3:6]; rg = sys.argv[6:9]; am = sys.argv[9:12]; qw = sys.argv[12]
shutil.rmtree(out, ignore_errors=True)
if os.path.isdir(src): shutil.copytree(src, out)
else: os.makedirs(out); zipfile.ZipFile(src).extractall(out)
p = os.path.join(out, 'solution.py'); s = open(p).read()
assert 'P_T0' not in s and 'R_A0' not in s and 'M_A0' not in s and 'Q_W15' not in s, 'already patched'
has_t = tp[0] != 'x'; has_r = rg[0] != 'x'; has_m = am[0] != 'x'; has_q = qw != 'x'
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
cst = ''
if has_t: cst += f'P_T0 = {float(tp[0])!r}; P_T1 = {float(tp[1])!r}; P_OLD = {float(tp[2])!r}      # large-tick pair: share of the second network by age\n'
if has_r: cst += f'R_A0 = {float(rg[0])!r}; R_A1 = {float(rg[1])!r}; R_OLD = {float(rg[2])!r}      # large-tick readout mix (w15) of the first network by age\n'
if has_m: cst += f'M_A0 = {float(am[0])!r}; M_A1 = {float(am[1])!r}; M_OLD = {float(am[2])!r}      # large-tick output amplitude by age\n'
if has_q: cst += f'Q_W15 = {float(qw)!r}      # readout mix of the WL network gated into the minGRU pair on the smallest tick\n'
rep('NF = 112\nWARM = 99\n', 'NF = 112\nWARM = 99\n' + cst)
ini = "        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None\n        self.page = -1.0\n        bside = (tag == \"b\" and self.mg is None and self.wl is not None)\n"
ini += ("        self.ptap = bside and self.wl.nm == 2\n        if self.ptap:\n            self.w0b = float(self.wl.Wf[0][3]); self.w1b = float(self.wl.Wf[1][3])\n            self.ptap = self.w0b > 1e-6 and self.w1b > 1e-6\n" if has_t else "        self.ptap = False\n")
ini += ("        self.rgate = bside and float(self.wl.Wf[0][3]) > 1e-6\n        if self.rgate: self.w15b = float(self.wl.Wf[0][7])\n" if has_r else "        self.rgate = False\n")
ini += ("        self.amp = bside\n" if has_m else "        self.amp = False\n")
rep("        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None\n\n    def set_reg(self, r):\n", ini + "\n    def set_reg(self, r):\n")
rst = "        self.page = -1.0\n"
if has_t: rst += "        if self.ptap:\n            self.wl.Wf[0][3] = self.w0b; self.wl.Wf[1][3] = self.w1b\n"
if has_r: rst += "        if self.rgate: self.wl.Wf[0][7] = self.w15b\n"
c = "    def reset(self):\n        if self.mg is not None: self.mg.reset()\n        if self.wl is not None: self.wl.reset()\n"
rep(c, c + rst)
stp = "        if self.wl is not None:\n            if not (self.ptap or self.rgate or self.amp):\n                return self.wl.step(x)\n            a = 0.0 if x[110] < -5.0 else self.page + 1.0\n            self.page = a\n"
if has_t: stp += "            if self.ptap:\n                if a <= P_T0: w1 = self.w1b\n                elif a >= P_T1: w1 = self.w1b * P_OLD\n                else: w1 = self.w1b * (1.0 + (P_OLD - 1.0) * (a - P_T0) / (P_T1 - P_T0))\n                self.wl.Wf[1][3] = w1; self.wl.Wf[0][3] = self.w0b + (self.w1b - w1)\n"
if has_r: stp += "            if self.rgate:\n                if a <= R_A0: wr = self.w15b\n                elif a >= R_A1: wr = R_OLD\n                else: wr = self.w15b + (R_OLD - self.w15b) * (a - R_A0) / (R_A1 - R_A0)\n                self.wl.Wf[0][7] = wr\n"
stp += "            y = self.wl.step(x)\n"
if has_m: stp += "            if self.amp and a > M_A0:\n                g = M_OLD if a >= M_A1 else 1.0 + (M_OLD - 1.0) * (a - M_A0) / (M_A1 - M_A0)\n                self.out[0] = y[0] * g; self.out[1] = y[1] * g\n                return self.out\n"
stp += "            return y\n        return self.mg.step(x)\n"
rep("        if self.wl is not None:\n            return self.wl.step(x)\n        return self.mg.step(x)\n", stp)
rep("            e = _SideEng(lib, z, tag)\n            e.set_reg(_selftest_reg(e, tag))\n", "            e = _SideEng(lib, z, tag)\n            e.ptap = False; e.rgate = False; e.amp = False      # reference rows were recorded without the row-dependent rules\n            e.set_reg(_selftest_reg(e, tag))\n")
if has_q:
    q = "        self.B = _SideEng(lib, z, \"b\", shared_wl=shared_wl)\n"
    rep(q, q + "        for e in (self.A0, self.A):      # z readout for the WL partner of the smallest-tick gate\n            if e is not None and e.wl is not None and e.mg is not None and e.qmix is not None and float(e.qmix[0, :3].max()) > 1e-7:\n                for m in range(e.wl.nm):\n                    if abs(float(e.wl.Wf[m][0])) > 1e-8: e.wl.Wf[m][4] = Q_W15\n")
open(p, 'w').write(s); print('patched', p, '| taper' if has_t else '|', 'readout-gate' if has_r else '', 'amplitude' if has_m else '', 'r0-partner' if has_q else '')
