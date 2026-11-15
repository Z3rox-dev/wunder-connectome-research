"""package patch (python side only): row-dependent rules on the large-tick side, by age = rows since the last i0 quote change.
 (1) pair taper: share of the SECOND network packaged value up to P_T0 rows, linear to P_OLD x that at P_T1, constant beyond (first network takes the rest);
 (2) readout gate: y/z readout mix (w15) of the FIRST network packaged value up to R_A0 rows, linear to R_OLD at R_A1, constant beyond.
The kernel reads both numbers from the head of the float weight array at every step (model weight = Wf[m][reg], w15 = Wf[m][4 + reg]), so the rules cost nothing.
The built-in self-test runs with the rules switched off (its reference rows were recorded without them).
usage: mkrow.py SRC(zip or dir) OUTDIR  T0 T1 OLD  A0 A1 ROLD      (use 'x x x' to leave a rule out)"""
import sys, os, zipfile, shutil
src, out = sys.argv[1], sys.argv[2]; tp = sys.argv[3:6]; rg = sys.argv[6:9]
shutil.rmtree(out, ignore_errors=True)
if os.path.isdir(src): shutil.copytree(src, out)
else: os.makedirs(out); zipfile.ZipFile(src).extractall(out)
p = os.path.join(out, 'solution.py'); s = open(p).read()
assert 'P_T0' not in s and 'R_A0' not in s, 'already patched'
has_t = tp[0] != 'x'; has_r = rg[0] != 'x'
a = 'NF = 112\nWARM = 99\n'; assert s.count(a) == 1
cst = ''
if has_t: cst += f'P_T0 = {float(tp[0])!r}; P_T1 = {float(tp[1])!r}; P_OLD = {float(tp[2])!r}      # large-tick pair: share of the second network by age\n'
if has_r: cst += f'R_A0 = {float(rg[0])!r}; R_A1 = {float(rg[1])!r}; R_OLD = {float(rg[2])!r}      # large-tick readout mix (w15) of the first network by age\n'
s = s.replace(a, a + cst)
b = "        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None\n\n    def set_reg(self, r):\n"; assert s.count(b) == 1
ini = "        self.cur_qm = self.qmix[r_init] if self.qmix is not None else None\n        self.page = -1.0\n        bside = (tag == \"b\" and self.mg is None and self.wl is not None)\n"
ini += ("        self.ptap = bside and self.wl.nm == 2\n        if self.ptap:\n            self.w0b = float(self.wl.Wf[0][3]); self.w1b = float(self.wl.Wf[1][3])\n            self.ptap = self.w0b > 1e-6 and self.w1b > 1e-6\n" if has_t else "        self.ptap = False\n")
ini += ("        self.rgate = bside and float(self.wl.Wf[0][3]) > 1e-6\n        if self.rgate: self.w15b = float(self.wl.Wf[0][7])\n" if has_r else "        self.rgate = False\n")
s = s.replace(b, ini + "\n    def set_reg(self, r):\n")
c = "    def reset(self):\n        if self.mg is not None: self.mg.reset()\n        if self.wl is not None: self.wl.reset()\n"; assert s.count(c) == 1
rst = "        self.page = -1.0\n"
if has_t: rst += "        if self.ptap:\n            self.wl.Wf[0][3] = self.w0b; self.wl.Wf[1][3] = self.w1b\n"
if has_r: rst += "        if self.rgate: self.wl.Wf[0][7] = self.w15b\n"
s = s.replace(c, c + rst)
d = "        if self.wl is not None:\n            return self.wl.step(x)\n        return self.mg.step(x)\n"; assert s.count(d) == 1
stp = "        if self.wl is not None:\n            if self.ptap or self.rgate:\n                a = 0.0 if x[110] < -5.0 else self.page + 1.0\n                self.page = a\n"
if has_t: stp += "                if self.ptap:\n                    if a <= P_T0: w1 = self.w1b\n                    elif a >= P_T1: w1 = self.w1b * P_OLD\n                    else: w1 = self.w1b * (1.0 + (P_OLD - 1.0) * (a - P_T0) / (P_T1 - P_T0))\n                    self.wl.Wf[1][3] = w1; self.wl.Wf[0][3] = self.w0b + (self.w1b - w1)\n"
if has_r: stp += "                if self.rgate:\n                    if a <= R_A0: wr = self.w15b\n                    elif a >= R_A1: wr = R_OLD\n                    else: wr = self.w15b + (R_OLD - self.w15b) * (a - R_A0) / (R_A1 - R_A0)\n                    self.wl.Wf[0][7] = wr\n"
s = s.replace(d, stp + "            return self.wl.step(x)\n        return self.mg.step(x)\n")
e = "            e = _SideEng(lib, z, tag)\n            e.set_reg(_selftest_reg(e, tag))\n"; assert s.count(e) == 1
s = s.replace(e, "            e = _SideEng(lib, z, tag)\n            e.ptap = False; e.rgate = False      # reference rows were recorded without the row-dependent rules\n            e.set_reg(_selftest_reg(e, tag))\n")
open(p, 'w').write(s); print('patched', p, 'taper' if has_t else '', 'readout gate' if has_r else '')
