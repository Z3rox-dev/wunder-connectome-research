"""Two views on ALL valid (11-10): original vs bid/ask mirror computed on the fly from fp16 (MirrorT, v4 tables), outputs swapped back; per group of members.  usage: python eval_mirror_full.py GROUP=N1,N2,.. ...  [saves SAVE_DIR/mv_<name>.npz with both views when CX_MVSAVE is set]"""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:]); MT = MirrorT().cuda(); sp = splits(); N = len(VX)
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); v2 = np.zeros(N, bool); v2[sp['v2']] = True
cells = [('ALL', np.ones(N, bool)), ('V2', v2), ('V1', ~v2)] + [(f'r{k}', rv == k) for k in range(4)] + [(f'r{k}V{2 - h}', (rv == k) & (v2 == (h == 0))) for k in (1, 2, 3) for h in (0, 1)]
sc = lambda p: np.array([score(yv[s], p[s].astype(np.float32), VM[s])[0] for _, s in cells])
print(' ' * 30 + ' '.join(f'{n:>7s}' for n, _ in cells), flush=True)
for a in sys.argv[1:]:
    g, ns = a.split('='); ns = ns.split(','); PO = np.zeros((N, L, 2), np.float32); PM = np.zeros((N, L, 2), np.float32); MS = []
    for n in ns:
        ck = torch.load(f'runs/{n}.pt', weights_only=False); cfg = dict(ck['cfg']); cfg.setdefault('qtd', 1); m = Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); MS.append(m)
    for i in range(0, N, 16):
        idx = np.arange(i, min(i + 16, N)); x0 = torch.from_numpy(np.asarray(VX[idx])).cuda().float(); rr = torch.from_numpy(rv[idx]).cuda()
        for x, out, flip in ((x0, PO, False), (MT(x0, rr).half().float(), PM, True)):
            pn = 0
            for m in MS:
                m.feat.um.reg_r = rr; st = None; ps = []
                for t in range(0, L, 5000):
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
                    ps.append(o.float()[..., :2])
                pn = pn + torch.cat(ps, 1)
            pn = pn / len(MS); out[idx] = (pn.flip(-1) if flip else pn).cpu().numpy()
    del MS; torch.cuda.empty_cache(); so = sc(PO); sm = sc(PM); sa = sc((PO + PM) / 2)
    print(f'{g + " original":<30s}' + ' '.join(f'{v:7.4f}' for v in so)); print(f'{g + " mirrored view":<30s}' + ' '.join(f'{v:7.4f}' for v in sm)); print(f'{"   diff":<30s}' + ' '.join(f'{v:+7.4f}' for v in sm - so))
    print(f'{g + " two-view average":<30s}' + ' '.join(f'{v:7.4f}' for v in sa)); print(f'{"   diff":<30s}' + ' '.join(f'{v:+7.4f}' for v in sa - so), flush=True)
    if os.environ.get('CX_MVSAVE'): np.savez(os.environ['CX_MVSAVE'] + f'/mv_{g}.npz', o=PO.astype(np.float16), m=PM.astype(np.float16))
