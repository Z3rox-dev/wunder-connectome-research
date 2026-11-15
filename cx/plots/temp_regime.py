"""Per-regime temperature on the class distribution before the E[|y|y]/E[|y|] readout (idea from the 2nd fresh-eyes agent).
Train-only members on all valid; readouts for a grid of temperatures, choose tau per regime x target on V1, score on V2 (and reverse)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
TAUS = [0.7, 0.85, 1.0, 1.15, 1.3]; names = sys.argv[1].split(',')
NS = len(U); P = np.zeros((len(TAUS), NS, L - 99, 2), np.float32)
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    nb = m.dist; m1, m0 = m.m1.float(), m.m0.float()
    for i in range(0, NS, 32):
        x = torch.from_numpy(np.asarray(VX[i:i + 32])).cuda().float(); st = None; lgs = []
        with torch.no_grad():
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): o, st = m(x[:, t:t + 5000], st)
                lgs.append(o.float()[..., 2:].view(*o.shape[:2], 2, nb)[:, :, :, :])
        lg = torch.cat(lgs, 1)[:, 99:]
        for k, tau in enumerate(TAUS):
            pr = (lg / tau).softmax(-1); p = (pr * m1).sum(-1) / ((pr * m0).sum(-1) + 1e-4)
            P[k, i:i + 32] += p.cpu().numpy() / len(names)
    print('done', n, flush=True)
y = np.asarray(VY)[:, 99:].astype(np.float32); msk = np.asarray(VM)[:, 99:].astype(np.float32)
def flat(ids, t, k):
    sel = msk[ids] > 0; yy = np.clip(y[ids][..., t][sel], -2, 2); pp = np.clip(P[k][ids][..., t][sel], -2, 2); ww = np.abs(yy)
    rr = np.broadcast_to(reg[ids][:, None], msk[ids].shape)[sel]; return yy, pp, ww, rr
def wpc(yy, pp, ww):
    s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
k1 = TAUS.index(1.0)
for fit, ev in (('v1', 'v2'), ('v2', 'v1')):
    tot = []
    for t in range(2):
        F = [flat(sp[fit], t, k) for k in range(len(TAUS))]; E = [flat(sp[ev], t, k) for k in range(len(TAUS))]
        ch = [k1] * 4
        for _ in range(2):        # coordinate ascent over regimes on the fit half
            for r in range(4):
                best = None
                for k in range(len(TAUS)):
                    c = ch.copy(); c[r] = k; rr = F[0][3]; pp = np.choose(np.searchsorted([0, 1, 2, 3], rr), [F[c[q]][1] for q in range(4)])
                    s = wpc(F[0][0], pp, F[0][2]); best = (s, k) if best is None or s > best[0] else best
                ch[r] = best[1]
        rr = E[0][3]; pp = np.choose(rr, [E[ch[q]][1] for q in range(4)])
        base = wpc(E[0][0], E[k1][1], E[0][2]); new = wpc(E[0][0], pp, E[0][2]); tot.append(new - base)
        print(f'fit {fit} eval {ev} t{t}: taus {[TAUS[c] for c in ch]} base {base:.5f} new {new:.5f} {new-base:+.5f}', flush=True)
    print(f'  mean delta {np.mean(tot):+.5f}')
for k, tau in enumerate(TAUS):
    print(f'global tau {tau}: all-valid ' + ' '.join(f'{wpc(*flat(np.arange(NS), t, k)[:3]):.5f}' for t in range(2)))
