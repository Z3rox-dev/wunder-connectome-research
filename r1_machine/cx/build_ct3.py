"""r1: third-generation teacher with WorldLOB5 members:  CT3 = (1 - c) * CT2 + c * W5,  c per regime (x cell group) from the honest cross-fit table.
predict : W5 = mean(WL5P x seeds) on train + valid (in sample, like every production teacher);
          W5xf = cross-fit on valid (WL5V1 -> V2 rows, WL5V2 -> V1 rows), single view; W5xf2 = the same with the 2-view bid/ask mirror average on r1-r3
score   : honest teacher-level table on ALL valid: CT2F against blends with W5xf / W5xf2, per regime x cell, cross-validated c, and a coarse automatic rule
build C : C = 'c0,c1,c2,c3' (per regime) or 'f0,f1,f2,f3,q0,q1,q2,q3' (fresh cells < 300 rows since the last i0 quote change, quiet cells >= 300 rows)
env CT3_2V=1: the production W5 (train + valid) and the F file use the 2-view average;  CT3_SEEDS=96,197: restrict the seeds"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
O = os.environ.get('CT3_O', '/dev/shm/tch/'); RP = os.environ.get('CT3_RP', 'runs_p/'); L = 20000; UN = np.array([.125, .241, .469, .657]); TWO = os.environ.get('CT3_2V', '0') == '1'
ALLS = [int(v) for v in os.environ.get('CT3_SEEDS', '96,197,300').split(',')]
HALF = os.environ.get('CT3_HALF', '0') == '1'      # CT3_HALF=1: early look with the V1 members only (honest on V2): cross-fit file filled on V2 rows, table on V2 sequences
SEEDS = [s for s in ALLS if os.path.exists(RP + f'WL5P_s{s}.pt')]; XSEEDS = [s for s in ALLS if os.path.exists(RP + f'WL5V1_s{s}.pt') and (HALF or os.path.exists(RP + f'WL5V2_s{s}.pt'))]
def predict(what):
    import common
    from common import load, splits, FASTSCAN
    from agy_exp.models_v5 import WorldLOB5Net
    from agy_exp.train_wlob5 import predict_wlob5
    from mirror import MirrorT
    FASTSCAN[0] = True; VX, _ = load('valid'); sp = splits(); v1 = np.sort(sp['v1']); v2 = np.sort(sp['v2']); t0 = time.time(); MIR = MirrorT().cuda()
    def mdl(n):
        ck = torch.load(RP + n + '.pt', weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB5Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd'], strict=True); m.eval(); return m
    pr = lambda m, X, idx, two=False: predict_wlob5(m, X, idx, bs=24, dev='cuda', chunk=2500, amp=True, mir=(MIR if two else None), mirreg=(1, 2, 3))
    if what in ('xf', 'all'):
        xf = np.zeros((1873, L, 2), np.float32); xf2 = np.zeros((1873, L, 2), np.float32)
        for s in XSEEDS:
            m = mdl(f'WL5V1_s{s}'); xf[v2] += pr(m, VX, v2); xf2[v2] += pr(m, VX, v2, True); del m
            if not HALF: m = mdl(f'WL5V2_s{s}'); xf[v1] += pr(m, VX, v1); xf2[v1] += pr(m, VX, v1, True); del m
            torch.cuda.empty_cache(); print('xfit seed', s, f'{time.time() - t0:.0f}s', flush=True)
        assert XSEEDS, 'no cross-fit seeds'
        np.save(O + 'valid_w5xf.npy', (xf / len(XSEEDS)).astype(np.float16)); np.save(O + 'valid_w5xf2.npy', (xf2 / len(XSEEDS)).astype(np.float16)); print('valid_w5xf / valid_w5xf2 seeds', XSEEDS, flush=True); del xf, xf2
    if what in ('prod', 'all'):
        TX, _ = load('train'); P = [mdl(f'WL5P_s{s}') for s in SEEDS]; assert P, 'no production members'; print('production members', SEEDS, '2-view' if TWO else '1-view', flush=True)
        for tag, X, n in (('valid', VX, 1873), ('train', TX, 10607)):
            n = min(n, int(os.environ.get('CT3_NMAX', '0')) or n)      # CT3_NMAX: short test only (use a test CT3_O)
            out = np.lib.format.open_memmap(O + f'{tag}_w5.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
            for c0 in range(0, n, 384):
                idx = np.arange(c0, min(n, c0 + 384)); out[c0:c0 + len(idx)] = (sum(pr(m, X, idx, TWO) for m in P) / len(P)).astype(np.float16); print(tag, c0, f'{time.time() - t0:.0f}s', flush=True)
            out.flush(); del out; os.rename(O + f'{tag}_w5.tmp.npy', O + f'{tag}_w5.npy')
    print('PREDICT_DONE', what, flush=True)
def score():
    for nm, f in (('CT2F', O + 'valid_tchCT2F.npy'), ('W5xf', O + 'valid_w5xf.npy'), ('W5xf2', O + 'valid_w5xf2.npy'), ('W4xf', O + 'valid_w4xf.npy')):
        if os.path.islink(f'/dev/shm/pred/{nm}.npy'): os.remove(f'/dev/shm/pred/{nm}.npy')
        if not os.path.exists(f'/dev/shm/pred/{nm}.npy'): os.symlink(f, f'/dev/shm/pred/{nm}.npy')
    from fbm import moments, agg, corr, sel, compose_score, NC, CELLN, N
    if os.path.exists('/dev/shm/pred/_mom_ct3score.npy'): os.remove('/dev/shm/pred/_mom_ct3score.npy')      # never reuse a cached table from an earlier run
    from fbm import V2 as V2I
    names = ['CT2F', 'W5xf', 'W5xf2', 'W4xf']; MOM = moments(names, tag='ct3score'); ALL = V2I if HALF else np.arange(N)
    def mix(c, k): v = np.zeros(4); v[0] = 1 - c; v[k] += c; return v
    print('honest (cross-fit) teacher level,', 'V2 ONLY (V1 members)' if HALF else 'ALL valid', '; c = share of the WorldLOB5 members; cross-fit seeds', XSEEDS)
    for k, nm in ((1, '1-view'), (2, '2-view')):
        print(f'--- W5 {nm}'); print(f"{'':10s}{'ALL':>8s}{'QW':>8s}" + ''.join(f'{"r%d" % r:>8s}' for r in range(4)))
        for c in (0, .1, .2, .3, .4, .5, .6, .8, 1.0):
            v = mix(c, k); print(f'c={c:<8}' + f'{compose_score(MOM, [v] * 4, ALL):8.4f}{compose_score(MOM, [v] * 4, ALL, cw=[1, 1, 1, 3, 5]):8.4f}' + ''.join(f'{corr(agg(MOM, sel(r, ALL)), v):8.4f}' for r in range(4)))
    print('pure W4xf ' + ' ' * 16 + ''.join(f'{corr(agg(MOM, sel(r, ALL)), mix(1.0, 3)):8.4f}' for r in range(4)))
    for r in range(4):
        print(f'-- r{r} cells  ' + ' '.join(f'{c:>8s}' for c in CELLN))
        for c in (0, .2, .4, .6, 1.0): print(f'   c={c:<5}  ' + ' '.join(f'{corr(agg(MOM, sel(r, ALL), [cc]), mix(c, 1)):8.4f}' for cc in range(NC)) + '   | 2-view ' + ' '.join(f'{corr(agg(MOM, sel(r, ALL), [cc]), mix(c, 2)):8.4f}' for cc in range(NC)))
    # cross-validated choice of c per regime (all cells, fresh cells, quiet cells) on random halves of the sequences, several splits
    cs = np.linspace(0, 1, 11); rule = {}
    for k, nm in ((1, '1-view'), (2, '2-view')):
        for grp, cells in (('all', None), ('fresh', [0, 1, 2]), ('quiet', [3, 4])):
            line = []
            for r in range(4):
                best, gain = [], []
                for sd in range(8):
                    half = np.random.RandomState(100 + sd).rand(N) < 0.5
                    for h in (True, False):
                        Af = agg(MOM, sel(r, ALL) & (half == h), cells) if cells else agg(MOM, sel(r, ALL) & (half == h)); At = agg(MOM, sel(r, ALL) & (half != h), cells) if cells else agg(MOM, sel(r, ALL) & (half != h))
                        cb = max(cs, key=lambda q: corr(Af, mix(q, k))); best.append(cb); gain.append(corr(At, mix(cb, k)) - corr(At, mix(0, k)))
                line.append((np.mean(best), np.mean(gain))); rule[(k, grp, r)] = (np.mean(best), np.mean(gain))
            print(f'CV {nm:7s}{grp:6s} ' + '  '.join(f'r{r}: c {b:.2f} gain {g * 1e4:+5.1f}e-4' for r, (b, g) in enumerate(line)))
    def pick(k, grp, r):
        b, g = rule[(k, grp, r)]; c = min(0.6, round(b, 1))
        return c if g >= 2e-4 else (round(c / 2, 2) if g > 0 else 0.0)
    for k in (1, 2): print(f'RULE{k} ' + ','.join(str(pick(k, 'all', r)) for r in range(4)) + '   (fresh/quiet: ' + ','.join(str(pick(k, 'fresh', r)) for r in range(4)) + ',' + ','.join(str(pick(k, 'quiet', r)) for r in range(4)) + ')')
def build(cv, part='all'):
    # part 'prod': the production files (train + valid in sample) for the long student phase;  part 'f': the honest cross-fit valid file for the F step;  'all': both
    cv = np.asarray(cv, np.float32); cf, cq = (cv, cv) if len(cv) == 4 else (cv[:4], cv[4:]); xfn = 'valid_w5xf2.npy' if TWO else 'valid_w5xf.npy'
    jobs = []
    if part in ('prod', 'all'): jobs += [('valid', 'valid_tchCT2.npy', 'valid_w5.npy', 'valid_tchCT3.npy'), ('train', 'train_tchCT2.npy', 'train_w5.npy', 'train_tchCT3.npy')]
    if part in ('f', 'all'): jobs += [('valid', 'valid_tchCT2F.npy', xfn, 'valid_tchCT3F.npy')]
    for tag, base, w5n, outn in jobs:
        reg = np.argmin(np.abs(np.load(f'data/{tag}_unit.npy')[:, None] - UN[None]), 1); cel = np.load(O + f'{tag}_cell.npy', mmap_mode='r'); ct = np.load(O + base, mmap_mode='r'); w5 = np.load(O + w5n, mmap_mode='r'); n = len(reg)
        out = np.lib.format.open_memmap(O + outn + '.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
        for c0 in range(0, n, 256):
            i = np.arange(c0, min(n, c0 + 256)); q = np.asarray(cel[c0:c0 + len(i)]).astype(np.int64) >= 3; c = np.where(q, cq[reg[i]][:, None], cf[reg[i]][:, None])[..., None]
            out[c0:c0 + len(i)] = ((1 - c) * np.asarray(ct[c0:c0 + len(i)], np.float32) + c * np.asarray(w5[c0:c0 + len(i)], np.float32)).astype(np.float16)
        if tag == 'valid' and w5n == xfn: assert float(np.abs(np.asarray(w5[::37], np.float32)).max(axis=(1, 2)).min()) > 0, 'cross-fit file has empty sequences (half mode?)'
        out.flush(); del out; os.rename(O + outn + '.tmp.npy', O + outn); print('built', outn, flush=True)
    if part in ('prod', 'all'):
        if os.path.lexists(O + 'train_tchCT3F.npy'): os.remove(O + 'train_tchCT3F.npy')
        os.symlink(O + 'train_tchCT3.npy', O + 'train_tchCT3F.npy'); print('CT3_READY c =', cv.tolist(), flush=True)
    if part in ('f', 'all'): print('CT3F_READY c =', cv.tolist(), '2-view' if TWO else '1-view', flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'predict': predict(sys.argv[2] if len(sys.argv) > 2 else 'all')
    elif sys.argv[1] == 'score': score()
    elif sys.argv[1] in ('build', 'buildprod', 'buildf'): build([float(v) for v in sys.argv[2].split(',')], {'build': 'all', 'buildprod': 'prod', 'buildf': 'f'}[sys.argv[1]])
