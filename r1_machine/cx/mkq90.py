"""build RT105q: RT105 with an amplitude factor on the large-tick rows older than Q_AGE rows since the last i0 quote change (python side only; kernel, weights and self-test untouched).
usage: mkq90.py SRCZIP OUTDIR AMP AGE"""
import sys, os, zipfile, shutil
src, out, amp, age = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
shutil.rmtree(out, ignore_errors=True); os.makedirs(out); zipfile.ZipFile(src).extractall(out)
p = os.path.join(out, 'solution.py'); s = open(p).read()
a = 'NF = 112\nWARM = 99\n'; assert s.count(a) == 1
s = s.replace(a, a + f'Q_AGE = {age!r}      # rows since the last i0 quote change (front-end state 563)\nQ_AMP = {amp!r}      # amplitude of the large-tick predictions on rows at least that old\n')
b1 = '            self.buf = []\n            return y.copy() if data_point.need_prediction else None\n        y = self.eng.step(x)\n        return y.copy() if data_point.need_prediction else None\n'
assert s.count(b1) == 1, s[-600:]
s = s.replace(b1, '            self.buf = []\n            return self._emit(y) if data_point.need_prediction else None\n        y = self.eng.step(x)\n        return self._emit(y) if data_point.need_prediction else None\n\n    def _emit(self, y):\n        o = y.copy()\n        if self.eng is self.B:\n            wl = self.B.wl\n            if wl is not None and float(wl.fe_s[563]) >= Q_AGE:\n                o *= Q_AMP\n        return o\n')
open(p, 'w').write(s); print('patched', p)
