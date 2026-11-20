"""Stage 2: distillation teachers, rebuilt from the label-only members of stage 1 with the competition formulas.

Original chain (see REPORT section 3.5):  CT (old minGRU + WorldLOB2/3 members) -> CT2 = CT + WorldLOB4 members
-> CT4 = W_CT4[r, cell] * W5 + (1 - W_CT4) * CT2  (cx/agy_exp/build_ct4.py)  -> CT6 = CT2 + (0.85 / W3[cell]) (CT4 - CT2) on r3
(r1_machine/cx/fx_mkct6.py).  Valid "F" teachers use the same formulas on cross-fitted predictions (twins trained on
train + V1 predict V2 and vice versa), so no valid sequence is predicted by a member that saw it.

Reproduction deviation (documented in README): the oldest generation (CT: minGRU MQ* ensembles + WorldLOB2/3 members)
is not rebuilt; the CT2 level is the WorldLOB4 member ensemble itself (CT2 := W4, CT2F := W4xf).  Everything from CT4 on
uses the original formulas and weights unchanged.

usage: build_teachers.py cells | predict | build | all
"""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common  # noqa: E402
from common import D, L, FASTSCAN, load, splits, score  # noqa: E402

RP = '/workspace/cx/runs_p/'
O = os.environ.get('TCH_OUT', '/dev/shm/repro_tch/')
UN = np.array([.125, .241, .469, .657], np.float32)
W_CT4 = np.array([[0.55, 0.55, 0.45, 0.00, 0.00],
                  [0.70, 0.70, 0.65, 0.60, 0.00],
                  [0.75, 0.75, 0.65, 0.35, 0.25],
                  [0.65, 0.65, 0.55, 0.45, 0.35]], np.float32)       # build_ct4.py
W3 = np.array([.65, .65, .55, .45, .35], np.float32)                # fx_mkct6.py (= W_CT4[3])
W6 = 0.85
RO_W15 = [0.55, 0.0, 0.0, 0.85]                                      # readout of the CT4 members (*_ro, ct4_infer logs)
N = {'train': 10607, 'valid': 1873}


def reg_of(tag):
    return np.argmin(np.abs(np.load(D + f'{tag}_unit.npy')[:, None] - UN[None]), 1)


def cells():
    """Quote-age cell per row: rows since the last i0 quote change (column 110 < -5), bins 20/100/300/1000 (cx/ct/ct_build.py)."""
    os.makedirs(O, exist_ok=True)
    pos = np.arange(L)
    for tag in ('valid', 'train'):
        f = O + f'{tag}_cell.npy'
        if os.path.exists(f):
            continue
        X, _ = load(tag)
        a = np.lib.format.open_memmap(f + '.tmp.npy', mode='w+', dtype=np.int8, shape=(N[tag], L))
        for s in range(N[tag]):
            ev = np.asarray(X[s][:, 110]).astype(np.float32) < -5
            last = np.maximum.accumulate(np.where(ev, pos, -1))
            ag = np.where(last >= 0, pos - last, 99999)
            a[s] = np.digitize(ag, [20, 100, 300, 1000]).astype(np.int8)
        a.flush(); del a; os.rename(f + '.tmp.npy', f); print('cells', tag, flush=True)


def _wl5(name):
    from agy_exp.models_v5 import WorldLOB5Net
    ck = torch.load(RP + name + '.pt', map_location='cpu', weights_only=False)
    cfg = {k: v for k, v in ck['cfg'].items() if k != 'arch'}
    m = WorldLOB5Net(ck['dscale'], **cfg).cuda()
    ck['sd']['w15'] = torch.tensor(RO_W15, dtype=ck['sd']['w15'].dtype)
    m.load_state_dict(ck['sd'], strict=True); m.eval(); return m


def _wl4(name):
    from agy_exp.models_v4 import WorldLOB4Net
    ck = torch.load(RP + name + '.pt', map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg']); cfg.pop('arch', None)
    m = WorldLOB4Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m


def _pred(kind, m, X, idx, mir):
    if kind == 'wl4':
        from agy_exp.train_wlob4 import predict_wlob4
        return predict_wlob4(m, X, idx, bs=24, dev='cuda', chunk=2500, amp=True)
    from agy_exp.train_wlob5 import predict_wlob5
    return predict_wlob5(m, X, idx, bs=24, dev='cuda', chunk=2500, amp=True, mir=mir, mirreg=(1, 2, 3))   # 2-view, as build_ct4


def predict(which):
    """which: w4 | rg | gla.  Writes {train,valid}_<which>.npy (in-sample production members) and valid_<which>xf.npy (cross-fit)."""
    FASTSCAN[0] = True
    from mirror import MirrorT
    mir = MirrorT().cuda()
    spec = {'w4': ('wl4', ['WL4P_s96', 'WL4P_s197', 'WL4P_s300'], [96]),
            'rg': ('wl5', ['WL5P_s96', 'WL5P_s197'], [96, 197]),
            'gla': ('wl5', ['WL5GP_s96', 'WL5GP_s197'], [96, 197])}[which]
    kind, prod, xseeds = spec
    load_m = _wl4 if kind == 'wl4' else _wl5
    pfx = {'w4': 'WL4', 'rg': 'WL5', 'gla': 'WL5G'}[which]
    sp = splits(); v1, v2 = np.sort(sp['v1']), np.sort(sp['v2']); t0 = time.time()
    VX, _ = load('valid')
    f = O + f'valid_{which}xf.npy'
    if not os.path.exists(f):
        xf = np.zeros((1873, L, 2), np.float32)
        for s in xseeds:
            m = load_m(f'{pfx}V1_s{s}'); xf[v2] += _pred(kind, m, VX, v2, mir); del m
            m = load_m(f'{pfx}V2_s{s}'); xf[v1] += _pred(kind, m, VX, v1, mir); del m
            torch.cuda.empty_cache()
        np.save(f, (xf / len(xseeds)).astype(np.float16)); del xf
        print(which, 'xfit done', f'{time.time() - t0:.0f}s', flush=True)
    P = [load_m(n) for n in prod]
    for tag in ('valid', 'train'):
        f = O + f'{tag}_{which}.npy'
        if os.path.exists(f):
            continue
        X, _ = load(tag)
        out = np.lib.format.open_memmap(f + '.tmp.npy', mode='w+', dtype=np.float16, shape=(N[tag], L, 2))
        for c0 in range(0, N[tag], 384):
            idx = np.arange(c0, min(N[tag], c0 + 384))
            out[c0:c0 + len(idx)] = (sum(_pred(kind, m, X, idx, mir) for m in P) / len(P)).astype(np.float16)
        out.flush(); del out; os.rename(f + '.tmp.npy', f)
        print(which, tag, f'{time.time() - t0:.0f}s', flush=True)


def build():
    for tag, F in (('valid', False), ('valid', True), ('train', False)):
        n = N[tag]; reg = reg_of(tag); cel = np.load(O + f'{tag}_cell.npy', mmap_mode='r'); sfx = 'xf' if F else ''
        w4 = np.load(O + f'valid_w4{sfx}.npy' if tag == 'valid' else O + 'train_w4.npy', mmap_mode='r')
        rg = np.load(O + (f'valid_rg{sfx}.npy' if tag == 'valid' else 'train_rg.npy'), mmap_mode='r')
        gla = np.load(O + (f'valid_gla{sfx}.npy' if tag == 'valid' else 'train_gla.npy'), mmap_mode='r')
        names = {k: O + f'{tag}_tch{k}{"F" if F else ""}.npy' for k in ('CT2', 'CT4', 'CT6')}
        outs = {k: np.lib.format.open_memmap(v + '.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2)) for k, v in names.items()}
        for c0 in range(0, n, 256):
            sl = slice(c0, min(n, c0 + 256)); r = reg[sl][:, None]; c = np.asarray(cel[sl]).astype(np.int64)
            ct2 = np.asarray(w4[sl], np.float32)
            a_gla = np.where((r == 3) & (c >= 3), np.float32(0.75), np.float32(0.45))[..., None]
            w5 = (1 - a_gla) * np.asarray(rg[sl], np.float32) + a_gla * np.asarray(gla[sl], np.float32)
            w = W_CT4[r, c][..., None]
            ct4 = w * w5 + (1 - w) * ct2
            k = (W6 / W3)[c][..., None]
            ct6 = np.where((r == 3)[..., None], ct2 + k * (ct4 - ct2), ct4)
            for nm, arr in (('CT2', ct2), ('CT4', ct4), ('CT6', np.clip(ct6, -4, 4))):
                assert np.isfinite(arr).all(); outs[nm][sl] = arr.astype(np.float16)
        for k, v in names.items():
            outs[k].flush(); del outs[k]; os.rename(v + '.tmp.npy', v)
        print('built', tag, 'F' if F else '', flush=True)
    # train side of the F teachers = production teacher (as in the competition: train_tchCT6F -> train_tchCT6)
    links = {f'train_tch{k}F.npy': f'train_tch{k}.npy' for k in ('CT2', 'CT4', 'CT6')}
    # Gen-7 teacher substitute: train side = CT6 (as train_tchCT7XF in the competition), valid side = cross-fitted CT6F
    links.update({'train_tchCT7R.npy': 'train_tchCT6.npy', 'valid_tchCT7R.npy': 'valid_tchCT6F.npy'})
    for lk, tgt in links.items():
        if os.path.lexists(O + lk): os.remove(O + lk)
        os.symlink(O + tgt, O + lk)
    # per-regime train subsets for the regime specialists (r1_machine/cx/fx_pspec_prep.sh)
    rt = reg_of('train')
    for r in range(4):
        np.save(D + f'all_r{r}.npy', np.flatnonzero(rt == r).astype(np.int64))
    # teacher quality table on valid (masked metric); F = honest cross-fit
    _, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')); y = np.asarray(VY); reg = reg_of('valid'); sp = splits()
    for nm in ('CT2', 'CT4', 'CT6', 'CT2F', 'CT4F', 'CT6F'):
        p = np.asarray(np.load(O + f'valid_tch{nm}.npy', mmap_mode='r'), np.float32)
        v2 = sp['v2']; rv = reg[v2]
        print(f'{nm:5s} ALL {score(y, p, VM)[0]:.5f} V2 {score(y[v2], p[v2], VM[v2])[0]:.5f} | ' +
              ' '.join(f'r{q} {score(y[v2][rv == q], p[v2][rv == q], VM[v2][rv == q])[0]:.5f}' for q in range(4)), flush=True)
    print('TEACHERS_READY', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'cells': cells()
    elif cmd == 'predict': predict(sys.argv[2])
    elif cmd == 'build': build()
    elif cmd == 'all':
        cells()
        for w in ('w4', 'rg', 'gla'): predict(w)
        build()
