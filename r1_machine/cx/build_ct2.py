"""r1: second-generation cell-conditional teacher with WorldLOB4 members.
Step A (GPU): member predictions  W4 = mean(WL4P x3) on train + valid (in-sample, like every production teacher); W4xf = cross-fit on valid (WL4V1 -> V2 rows, WL4V2 -> V1 rows).
Step B: CT2 = (1 - b) * CT + b * (wo * old + (1 - wo) * W4),  b = share of WL4 inside the WorldLOB part (per regime), wo / old exactly as in Claude-1's ct_build.py
        CT2F (valid, honest) = (1 - b) * CTF + b * (wo * oldF + (1 - wo) * W4xf)
usage: build_ct2.py predict | score | build B0,B1,B2,B3"""
import numpy as np, sys, os, time, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
O = os.environ.get('CT2_O', '/dev/shm/tch/'); RP = os.environ.get('CT2_RP', 'runs_p/'); L = 20000; UN = np.array([.125, .241, .469, .657])      # CT2_O / CT2_RP: alternative directories (smoke tests)
WOLD = np.array([[.35, .35, .65, 1.0, 1.0], [.35, .35, .35, .35, .50], [.35, .50, .50, 1.0, 1.0], [.35, .35, .50, .50, 1.0]], np.float32)
SEEDS = [s for s in (96, 197, 300) if os.path.exists(RP + f'WL4P_s{s}.pt')]
def predict():
    import common
    from common import load, splits, FASTSCAN
    from agy_exp.models_v4 import WorldLOB4Net
    from agy_exp.train_wlob4 import predict_wlob4
    FASTSCAN[0] = True; TX, _ = load('train'); VX, _ = load('valid'); sp = splits(); v1 = np.sort(sp['v1']); v2 = np.sort(sp['v2']); t0 = time.time()
    def mdl(n):
        ck = torch.load(RP + n + '.pt', weights_only=False, map_location='cpu'); cfg = dict(ck['cfg']); cfg.pop('arch'); m = WorldLOB4Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m
    pr = lambda m, X, idx: predict_wlob4(m, X, idx, bs=24, dev='cuda', chunk=2500, amp=True)
    xf = np.zeros((1873, L, 2), np.float32); nxf = 0
    for s in (96, 197, 300):
        if os.path.exists(RP + f'WL4V1_s{s}.pt') and os.path.exists(RP + f'WL4V2_s{s}.pt'):
            m = mdl(f'WL4V1_s{s}'); xf[v2] += pr(m, VX, v2); del m; m = mdl(f'WL4V2_s{s}'); xf[v1] += pr(m, VX, v1); del m; nxf += 1; torch.cuda.empty_cache(); print('xfit seed', s, f'{time.time() - t0:.0f}s', flush=True)
    if nxf: np.save(O + 'valid_w4xf.npy', (xf / nxf).astype(np.float16)); print('valid_w4xf seeds', nxf, flush=True)
    del xf
    P = [mdl(f'WL4P_s{s}') for s in SEEDS]; print('production members', SEEDS, flush=True)
    for tag, X, n in (('valid', VX, 1873), ('train', TX, 10607)):
        out = np.lib.format.open_memmap(O + f'{tag}_w4.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
        for c0 in range(0, n, 384):
            idx = np.arange(c0, min(n, c0 + 384)); out[c0:c0 + len(idx)] = (sum(pr(m, X, idx) for m in P) / len(P)).astype(np.float16); print(tag, c0, f'{time.time() - t0:.0f}s', flush=True)
        out.flush(); del out; os.rename(O + f'{tag}_w4.tmp.npy', O + f'{tag}_w4.npy')
    print('PREDICT_DONE', flush=True)
def parts(tag, F=False):
    reg = np.argmin(np.abs(np.load(f'data/{tag}_unit.npy')[:, None] - UN[None]), 1); cel = np.load(O + f'{tag}_cell.npy', mmap_mode='r')
    if F: ct = np.load(O + 'valid_tchCTF.npy', mmap_mode='r'); a = np.load(O + 'valid_tchMQUAF.npy', mmap_mode='r'); b = np.load(O + 'valid_tchMQUBF.npy', mmap_mode='r'); b2 = None; w4 = np.load(O + 'valid_w4xf.npy', mmap_mode='r')
    else: ct = np.load(O + f'{tag}_tchCT.npy', mmap_mode='r'); a = np.load(O + f'{tag}_tchMQU0c.npy', mmap_mode='r'); b = np.load(O + f'{tag}_tchMQ3B.npy', mmap_mode='r'); b2 = np.load(O + f'{tag}_tchMQ3PB.npy', mmap_mode='r'); w4 = np.load(O + f'{tag}_w4.npy', mmap_mode='r')
    return reg, cel, ct, a, b, b2, w4
def ct4_block(reg, cel, a, b, b2, w4, i):      # wo * old + (1 - wo) * W4 for sequences i (contiguous index array)
    lo, hi = i[0], i[-1] + 1; r = reg[i]; ob = np.asarray(b[lo:hi], np.float32) if b2 is None else 0.5 * (np.asarray(b[lo:hi], np.float32) + np.asarray(b2[lo:hi], np.float32))
    old = np.where((r == 3)[:, None, None], ob, np.asarray(a[lo:hi], np.float32)); wo = WOLD[r[:, None], np.asarray(cel[lo:hi]).astype(np.int64)][..., None]
    return wo * old + (1 - wo) * np.asarray(w4[lo:hi], np.float32)
def score():      # honest teacher-level table on valid (cross-fit): CTF vs the pure-WL4 variant CT4F and blends, per regime x cell, through the moments tool
    reg, cel, ct, a, b, b2, w4 = parts('valid', F=True); n = 1873
    c4 = np.lib.format.open_memmap('/dev/shm/pred/CT4F.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
    for c0 in range(0, n, 256):
        i = np.arange(c0, min(n, c0 + 256)); c4[c0:c0 + len(i)] = ct4_block(reg, cel, a, b, b2, w4, i).astype(np.float16)
    c4.flush(); del c4
    for nm, f in (('CTF', O + 'valid_tchCTF.npy'), ('W4xf', O + 'valid_w4xf.npy')):
        if os.path.islink(f'/dev/shm/pred/{nm}.npy'): os.remove(f'/dev/shm/pred/{nm}.npy')
        os.symlink(f, f'/dev/shm/pred/{nm}.npy')
    from fbm import moments, agg, corr, sel, compose_score, NC, CELLN, N
    for f_ in ('/dev/shm/pred/_mom_ct2score.npy',):
        if os.path.exists(f_): os.remove(f_)      # never reuse a cached table from an earlier run
    names = ['CTF', 'CT4F', 'W4xf']; MOM = moments(names, tag='ct2score'); K = 3; ALL = np.arange(N)
    mix = lambda bb: np.array([1 - bb, bb, 0.0])
    print('honest (cross-fit) teacher level, ALL valid; b = share of WL4 inside the WorldLOB part')
    print(f"{'':10s}{'ALL':>8s}{'QW':>8s}" + ''.join(f'{"r%d" % r:>8s}' for r in range(4)))
    for bb in (0, .3, .5, .7, 1.0):
        v = mix(bb); print(f'b={bb:<8}' + f'{compose_score(MOM, [v] * 4, ALL):8.4f}{compose_score(MOM, [v] * 4, ALL, cw=[1, 1, 1, 3, 5]):8.4f}' + ''.join(f'{corr(agg(MOM, sel(r, ALL)), v):8.4f}' for r in range(4)))
    print('pure W4xf  ' + ''.join(f'{corr(agg(MOM, sel(r, ALL)), np.array([0, 0, 1.0])):8.4f}' for r in range(4)))
    for r in range(4):
        print(f'-- r{r} cells ' + ' '.join(f'{c:>8s}' for c in CELLN))
        for bb in (0, .3, .5, .7, 1.0): print(f'   b={bb:<5}  ' + ' '.join(f'{corr(agg(MOM, sel(r, ALL), [c]), mix(bb)):8.4f}' for c in range(NC)))
        print('   W4xf     ' + ' '.join(f'{corr(agg(MOM, sel(r, ALL), [c]), np.array([0, 0, 1.0])):8.4f}' for c in range(NC)))
    # cross-validated choice of b per regime on halves of the sequences
    rng = np.random.RandomState(3); half = rng.rand(N) < 0.5; bs = np.linspace(0, 1, 11)
    for r in range(4):
        res = []
        for h in (True, False):
            Af = agg(MOM, sel(r, ALL) & (half == h)); At = agg(MOM, sel(r, ALL) & (half != h)); bb = max(bs, key=lambda q: corr(Af, mix(q))); res.append((bb, corr(At, mix(bb)) - corr(At, mix(0))))
        print(f'r{r}: best b on halves {res[0][0]:.1f}/{res[1][0]:.1f}, cross-fitted gain over CTF {np.mean([x[1] for x in res]) * 1e4:+.1f}e-4')
def build(bv):
    bv = np.asarray(bv, np.float32)
    for tag, F, outn in (('valid', False, 'valid_tchCT2.npy'), ('valid', True, 'valid_tchCT2F.npy'), ('train', False, 'train_tchCT2.npy')):
        reg, cel, ct, a, b, b2, w4 = parts(tag, F); n = len(reg); out = np.lib.format.open_memmap(O + outn + '.tmp.npy', mode='w+', dtype=np.float16, shape=(n, L, 2))
        for c0 in range(0, n, 256):
            i = np.arange(c0, min(n, c0 + 256)); bb = bv[reg[i]][:, None, None]; out[c0:c0 + len(i)] = ((1 - bb) * np.asarray(ct[c0:c0 + len(i)], np.float32) + bb * ct4_block(reg, cel, a, b, b2, w4, i)).astype(np.float16)
        out.flush(); del out; os.rename(O + outn + '.tmp.npy', O + outn); print('built', outn, flush=True)
    np.save(O + 'train_tchCT2F.npy', np.zeros(1, np.float16)); print('CT2_READY b =', bv.tolist(), flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'predict': predict()
    elif sys.argv[1] == 'score': score()
    elif sys.argv[1] == 'build': build([float(v) for v in sys.argv[2].split(',')])
