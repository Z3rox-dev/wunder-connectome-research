"""Stage 6: assemble the submission from the retrained networks, with the competition builders.

  A. base package: the RT174f package format, with the side-A minGRU pair replaced by the retrained MA15CT4F_s96 (0.65)
     + MA25CT4F_s197 (0.35)  (cx/agy_exp/build_wlob5_sub.py --A_mg path, as in r1_machine/cx/fx_build191.sh);
     the regime classifier / decode constants are the package constants of the competition build.
  B. RT122v6 = base + Gen-7 regime specialists (other_session_shm/agy_day/build_gen7_subs.py, unchanged logic)
  C. RT125v6 = RT122v6 + second r3 route (PROD_SPC6 / PROD_SPG6 soups) + per-state rule refitted on the data
     (other_session_shm/agy_day/build_rt125v6.py, unchanged logic)
Only file locations are redirected.  usage: pack_rt125.py OUT_DIR
"""
import io
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path('/workspace/repo')
sys.path.insert(0, '/workspace/cx')
sys.path.insert(0, str(REPO / 'other_session_shm/agy_day'))
os.chdir('/workspace/cx')
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else '/workspace/repro/pkg')
OUT.mkdir(parents=True, exist_ok=True)
Path('/dev/shm/agy_day/tmp').mkdir(parents=True, exist_ok=True)
RUNS = Path('/workspace/cx/runs_repro')
RT174 = REPO / 'packages/submission_RT174f_ct46f_regspec_r13pair_mgct4_r0gateU85_fastk_int8.zip'

# ---------------- A. base package with the retrained minGRU pair
from agy_exp.build_wlob4_sub import _pack_mg_any, _qtables  # noqa: E402

base_zip = OUT / 'base_rt174r.zip'
work = OUT / 'base_work'
shutil.rmtree(work, ignore_errors=True); work.mkdir()
with zipfile.ZipFile(RT174) as zf:
    for fn in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob5_c.c'):
        zf.extract(fn, work)
z = dict(np.load(work / 'weights.npz', allow_pickle=False))
mg = [('/workspace/cx/runs/MA15CT4F_s96.pt', 0.65), ('/workspace/cx/runs/MA25CT4F_s197.pt', 0.35)]
n = len(mg)
PQ = [_pack_mg_any(ck, False, [n * w, n * w, n * w, 1.0]) for ck, w in mg]
for k in [k for k in list(z) if k.startswith(('a_f', 'a_h', 'a_m10', 'a_qtd')) or k == 'a_dims']:
    z.pop(k)
z['a_dims'] = np.array([d for (_, d, _, _, _, _), _ in PQ], np.int32)
for i, (((Fp, Hp), _, m10_r, m10s, hwr, hbr), _) in enumerate(PQ):
    z[f'a_f{i}'] = Fp; z[f'a_h{i}'] = Hp
    if m10_r is not None: z[f'a_m10_{i}'] = m10_r
    if m10s is not None: z[f'a_m10s_{i}'] = m10s
    assert hwr is None and hbr is None
qi = [i for i, (_, q) in enumerate(PQ) if q]
if qi:
    z['a_qtd'] = np.array(qi, np.int32); z['qtd_cs'] = _qtables()['cs']; z['qtd_ms'] = _qtables()['ms']
np.savez_compressed(work / 'weights.npz', **z)
with zipfile.ZipFile(base_zip, 'w', zipfile.ZIP_DEFLATED) as zo:
    for fn in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob5_c.c'):
        zo.write(work / fn, fn)
shutil.rmtree(work)
print('BASE', base_zip, 'minGRU qtd', qi, flush=True)

# ---------------- B. RT122v6 with the retrained Gen-7 specialists
import build_gen7_subs as b7  # noqa: E402

b7.BASE_ZIP = str(base_zip)
b7.PROD_DIR = RUNS
rt122 = OUT / 'submission_RT122v6_repro.zip'
stem, _, a_specs, b_specs = next(p for p in b7.PORTFOLIOS if p[0] == 'RT122v6')
b7.build_one(stem, str(rt122), a_specs, b_specs)

# ---------------- C. RT125v6
import build_rt125v6 as b125  # noqa: E402

b125.BASE_ZIP = str(base_zip)
b125.RT122_ZIP = str(rt122)
b125.PROD_DIR = RUNS
b125.TR_PAIR_ZIP = Path('/dev/shm/agy_day/tmp/tr_pair_v6_repro.zip')
b125.STAGE_125 = Path('/dev/shm/agy_day/tmp/stage_125_repro')
b125.OUT_ZIP = OUT / 'submission_RT125v6_repro.zip'
b125.main()

# compare the refitted per-state rule with the shipped one (the rule depends on the data only)
with zipfile.ZipFile(REPO / 'packages/submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip') as zf:
    zo = np.load(io.BytesIO(zf.read('weights.npz')))
with zipfile.ZipFile(b125.OUT_ZIP) as zf:
    zn = np.load(io.BytesIO(zf.read('weights.npz')))
for k in sorted(k for k in zo.files if k.startswith(('pr_', 'clf_', 'rt_', 'sw'))):
    print(f'{k:10s} identical={np.array_equal(zo[k], zn[k])} max|diff|={float(np.max(np.abs(zo[k].astype(np.float64) - zn[k].astype(np.float64)))):.3g}')
print('PACK_DONE', b125.OUT_ZIP, flush=True)
