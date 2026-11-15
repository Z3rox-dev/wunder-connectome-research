#!/bin/bash
# one-time preparation: patched trainer copy (valid sequences restricted to one regime via CX_VREG), regime subsets of ALL train sequences, teacher links (train = CT6, valid = cross-fitted CT3F)
cd /workspace/cx; PY=/venv/main/bin/python
$PY - <<'PY'
s = open('/workspace/cx/agy_exp/train_wlob5.py').read()
a = "    _va = {'': np.zeros(0, int), 'v1': sp['v1'], 'v2': sp['v2'], 'all': np.arange(1873)}[a.addvalid]\n"
assert s.count(a) == 1
b = a + "    if os.environ.get('CX_VREG', '') != '':      # regime specialists: valid sequences of one regime only\n        _vr = int(os.environ['CX_VREG']); _va = _va[np.argmin(np.abs(VUNIT[_va][:, None] - np.array([.125, .241, .469, .657])[None]), 1) == _vr]; print('valid restricted to regime', _vr, len(_va), flush=True)\n"
open('/workspace/cx/agy_exp/train_wlob5_vr.py', 'w').write(s.replace(a, b))
import numpy as np
UN = np.array([.125, .241, .469, .657]); R = np.argmin(np.abs(np.load('/workspace/cx/data/train_unit.npy')[:, None] - UN[None]), 1)
for r in range(4): np.save(f'/workspace/cx/data/all_r{r}.npy', np.flatnonzero(R == r)); print('all r%d' % r, int((R == r).sum()))
PY
mkdir -p /workspace/tch_oof/sp6; ln -sfn /workspace/tch_oof/ct6/train_tchCT6.npy /workspace/tch_oof/sp6/train_tchSP6.npy; ln -sfn /dev/shm/tch/valid_tchCT3F.npy /workspace/tch_oof/sp6/valid_tchSP6.npy; ls -la /workspace/tch_oof/sp6/ | cut -c25-140
$PY -c "import ast,sys; ast.parse(open('/workspace/cx/agy_exp/train_wlob5_vr.py').read()); print('patched trainer parses')"
grep -n "CX_VREG" agy_exp/train_wlob5_vr.py | cut -c1-120
