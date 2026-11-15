"""Warm start across chained windows: for valid sequences whose predecessor window is known (data/valid_chain_pos.npy, end->start NN links),
run the model over the predecessor first and carry its recurrent state into the sequence; compare with the usual cold start.
Upper bound of a test-time 'stream memory' (needs the predecessor to be served first). python plots/warm_chain.py MODEL [MODEL..]"""
import numpy as np, torch, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); C = np.load(D + 'valid_chain_pos.npy')
UV = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(UV[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
key = {(c, p): i for i, (c, p) in enumerate(C.T)}
pairs = [(key[(c, p - 1)], i) for i, (c, p) in enumerate(C.T) if p > 0 and (c, p - 1) in key]
pred, seq = np.array([a for a, b in pairs]), np.array([b for a, b in pairs]); print('linked sequences', len(seq), flush=True)
def run(m, ids, prev=None, bs=32, ch=5000):
    out = np.zeros((len(ids), L, 2), np.float32)
    for i in range(0, len(ids), bs):
        st = None
        with torch.no_grad():
            if prev is not None:
                xp = torch.from_numpy(np.asarray(VX[prev[i:i + bs]])).cuda().float()
                for t in range(0, L, ch):
                    with torch.autocast('cuda', dtype=torch.bfloat16): _, st = m(xp[:, t:t + ch], st)
            x = torch.from_numpy(np.asarray(VX[ids[i:i + bs]])).cuda().float(); ps = []
            for t in range(0, L, ch):
                with torch.autocast('cuda', dtype=torch.bfloat16): o, st = m(x[:, t:t + ch], st)
                ps.append(o.float()[..., :2])
        out[i:i + bs] = torch.cat(ps, 1).cpu().numpy()
    return out
y = np.asarray(VY[seq]); mk = np.asarray(VM[seq]); r = rv[seq]
early = np.zeros_like(mk); early[:, :2000] = mk[:, :2000]
for n in sys.argv[1:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    for nm, prev in [('cold', None), ('warm', pred)]:
        p = run(m, seq, prev)
        pr = ' '.join('%.4f' % score(y[r == g], p[r == g], mk[r == g])[0] for g in range(4))
        print(f'{n:16s} {nm}: linked seqs {score(y, p, mk)[0]:.4f} rows<2000 {score(y, p, early)[0]:.4f} regimes [{pr}]', flush=True)
