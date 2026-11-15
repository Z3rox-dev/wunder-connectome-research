"""11-12: which LOCAL population ranks large-tick models like the SITE does?  Site facts on r3: old B recipe (old front-end + slow context) >> WLOB2 (-.0023 global).
Solo-train families (trained on the train period 'fit' only) scored on (1) all VALID with the true mask, (2) VALID with predicted-mask weights, (3) train HOLD-out (400 unseen sequences of the TRAIN period, predicted-mask weights).
usage: python judge_table.py FAM=CK1,CK2 ...   (WLOB2 checkpoints are looked up in agy_exp/runs, the others in runs/).  r3 predictions saved (fp16) in scratch for later cell analyses."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
import common
from common import *
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
FASTSCAN[0] = True
Q = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'; OUT = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/jt/'; os.makedirs(OUT, exist_ok=True)
X, Y = load('train'); VX, VY = load('valid'); sp = splits(); H = sp['hold']; UN = np.array([.125, .241, .469, .657])
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1)[H]; RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
CT = np.load(D + 'lt_cluster_train.npy')[H]; CV = np.load(D + 'lt_cluster_valid.npy')
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); VPM = np.asarray(np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')[:]).astype(np.float32); HPM = np.asarray(np.load(D + 'train_pm.npy', mmap_mode='r')[H]).astype(np.float32)
yv = np.asarray(VY[:]).astype(np.float32); yh = np.asarray(Y[H]).astype(np.float32)
def cells(R, C): return [('ALL', R >= 0)] + [(f'r{k}', R == k) for k in range(4)] + [('r3noc1', (R == 3) & (C != 1)), ('c0', (R == 3) & (C == 0)), ('c1', (R == 3) & (C == 1)), ('c2', (R == 3) & (C == 2))]
CVc = cells(RV, CV); CHc = cells(RT, CT)
def sc(y, p, m, cl): return np.array([score(y[s], np.ascontiguousarray(p[s]), m[s])[0] if s.any() else np.nan for _, s in cl])
def pred(n, XX, idx):
    f = f'agy_exp/runs/{n}.pt' if os.path.exists(f'agy_exp/runs/{n}.pt') else f'runs/{n}.pt'; ck = torch.load(f, weights_only=False, map_location='cpu'); cfg = dict(ck['cfg'])
    if cfg.get('arch') == 'wlob2':
        cfg.pop('arch'); m = WorldLOB2Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict_wlob2(m, XX, idx, bs=16, dev='cuda', chunk=2500, amp=True)
    q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1); m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda(); m.load_state_dict(ck['sd']); m.eval(); return predict(m, XX, np.asarray(idx), bs=16, chunk=5000)
fams = [(a.split('=')[0], a.split('=')[1].split(',')) for a in sys.argv[1:]]; RES = {}
for fam, cks in fams:
    pv = 0; ph = 0
    for n in cks:
        fq = Q + f'q_{n}.npz'; v = np.load(fq)['v'].astype(np.float32) if os.path.exists(fq) else (np.zeros((1873, L, 2), np.float32) if os.environ.get('HOLDONLY') else pred(n, VX, np.arange(1873))); h = pred(n, X, H); pv = pv + v / len(cks); ph = ph + h / len(cks); torch.cuda.empty_cache()
    np.savez(OUT + f'{fam}_r3.npz', v=pv[RV == 3].astype(np.float16), h=ph[RT == 3].astype(np.float16))
    RES[fam] = (sc(yv, pv, VM, CVc), sc(yv, pv, VPM, CVc), sc(yh, ph, HPM, CHc)); print('done', fam, cks, flush=True)
names = [n for n, _ in CVc]; base = fams[0][0]
print('sequences: valid r3 %d (c0 %d c1 %d c2 %d) | hold r3 %d (c0 %d c1 %d c2 %d)' % ((RV == 3).sum(), ((RV == 3) & (CV == 0)).sum(), ((RV == 3) & (CV == 1)).sum(), ((RV == 3) & (CV == 2)).sum(), (RT == 3).sum(), ((RT == 3) & (CT == 0)).sum(), ((RT == 3) & (CT == 1)).sum(), ((RT == 3) & (CT == 2)).sum()))
for j, pop in enumerate(('VALID, true mask (out of period)', 'VALID, predicted-mask weights', 'HOLD = unseen sequences of the TRAIN period, predicted-mask weights')):
    print(f'=== {pop}'); print(' ' * 14 + ' '.join(f'{n:>8s}' for n in names))
    for fam, _ in fams: print(f'{fam:<14s}' + ' '.join(f'{v:8.4f}' for v in RES[fam][j]))
    for fam, _ in fams[1:]: print(f'{fam + " - " + base:<14s}'[:14] + ' '.join(f'{v:+8.4f}' for v in RES[fam][j] - RES[base][j]))
