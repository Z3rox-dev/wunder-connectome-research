"""Post-hoc use of the label support law (11-10): given the exact spread s (ticks) of the row, y/unit + s is never a negative odd integer.
In-period tick-1 students (25 integer-tick classes, never saw V2): (1) how much probability do they put on impossible classes? (2) does zeroing those classes before the read-out E[|y|y]/E[|y|] help on V2?
usage: python zmask.py NAME1,NAME2"""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
names = sys.argv[1].split(','); VX, VY = load('valid'); sp = splits(); I2 = sp['v2']; VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I2]; yv = np.asarray(VY[I2]); MT = MirrorT().cuda()
UALL = np.load(D + 'valid_unit.npy'); UN = np.array([.125, .241, .469, .657]); RALL = np.argmin(np.abs(UALL[:, None] - UN[None]), 1); rv = RALL[I2]; N = len(I2)
YB = torch.tensor([np.nan] * 4 + list(range(-8, 9)) + [np.nan] * 4, device='cuda')        # integer tick value of the 25 classes (nan = merged tail classes, never masked)
MS = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); qtd_ = ck['cfg'].get('qtd', 0 if ('feat.um.W0' in ck['sd'] or ck['cfg'].get('unmix') != 1) else 1); m = Net(ck['dscale'], **{**ck['cfg'], 'qtd': qtd_}).cuda(); m.load_state_dict(ck['sd']); m.eval(); assert m.dist == 25 and getattr(m, 'tick', 0) == 1, (n, m.dist, getattr(m, 'tick', 0)); MS.append((m, qtd_))
P0 = np.zeros((N, L, 2), np.float32); P1 = np.zeros((N, L, 2), np.float32); P2 = np.zeros((N, L, 2), np.float32); imp = np.zeros((4, 2)); cnt = np.zeros(4); sok = np.zeros(4); stot = np.zeros(4)
with torch.no_grad():
    for i in range(0, N, 16):
        idx = I2[i:i + 16]; x = torch.from_numpy(np.asarray(VX[idx])).cuda().float(); rr = torch.from_numpy(RALL[idx]).cuda(); mk = torch.from_numpy(VM[i:i + 16]).cuda()
        s = torch.zeros(x.shape[:2], device='cuda'); good = torch.zeros(x.shape[:2], dtype=torch.bool, device='cuda')
        for k in torch.unique(rr).tolist():
            q = rr == k; u = MT.dec(MT.pq[k], x[q][..., :22]) / MT.nw; mb = u[..., :11] @ MT.pA0.T; ma = u[..., 11:] @ MT.pA1.T; sv = -(mb[..., 1] + ma[..., 1]) / 2; s[q] = sv.round().float(); good[q] = ((sv - sv.round()).abs() < .05) & (sv.round() >= 1)
        pr = 0; p0 = 0
        for m, qtd_ in MS:
            m.tick_r = rr
            if qtd_: m.feat.um.reg_r = rr
            st = None; ps = []
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
                ps.append(o.float())
            o = torch.cat(ps, 1); p0 = p0 + o[..., :2] / len(MS); pr = pr + o[..., 2:52].view(*o.shape[:2], 2, 25).softmax(-1) / len(MS)
        m = MS[0][0]; m1 = m.m1r[rr][:, None]; m0 = m.m0r[rr][:, None]
        z = YB[None, None, :] + s[..., None]; bad = (z < 0) & (torch.remainder(z, 2) == 1) & good[..., None]            # (B, L, 25) impossible classes given the spread
        prm = pr * (~bad[:, :, None, :]).float()
        pe = (pr * m1).sum(-1) / ((pr * m0).sum(-1) + 1e-4); pm = (prm * m1).sum(-1) / ((prm * m0).sum(-1) + 1e-4)
        P0[i:i + 16] = p0.cpu().numpy(); P1[i:i + 16] = pe.cpu().numpy(); P2[i:i + 16] = pm.cpu().numpy()
        mass = (pr * bad[:, :, None, :].float()).sum(-1)       # (B, L, 2)
        for k in torch.unique(rr).tolist():
            q = (rr == k)[:, None] & mk; q[:, :WARM] = False; imp[k] += mass[q].sum(0).cpu().numpy(); cnt[k] += float(q.sum()); sok[k] += float((good & q).sum()); stot[k] += float(q.sum())
cells = [('V2', rv >= 0)] + [(f'r{k}', rv == k) for k in range(4)]; sc = lambda p: np.array([score(yv[c], p[c], VM[c])[0] for _, c in cells])
a, b, c = sc(P0), sc(P1), sc(P2)
print('models', names); print('scored rows with a reliable exact spread, per regime:', (sok / stot).round(4)); print('mean probability on IMPOSSIBLE classes (scored rows), t0 / t1 per regime:'); [print(f'   r{k}: {imp[k, 0] / cnt[k]:.4f} / {imp[k, 1] / cnt[k]:.4f}') for k in range(4)]
print(' ' * 34 + ' '.join(f'{n:>8s}' for n, _ in cells)); print(f'{"mean of the models read-outs":<34s}' + ' '.join(f'{v:8.4f}' for v in a)); print(f'{"read-out of the mean distribution":<34s}' + ' '.join(f'{v:8.4f}' for v in b)); print(f'{"  + impossible classes zeroed":<34s}' + ' '.join(f'{v:8.4f}' for v in c)); print(f'{"  gain of the zeroing":<34s}' + ' '.join(f'{v:+8.4f}' for v in c - b))
