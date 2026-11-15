"""Idea from heteroscedastic literature (Seitzer 2022) with a FREE sigma: spread of the categorical head's own distribution.
p' = p / sigma^k, sigma = sqrt(E[y^2]-E[y]^2) of the bin distribution (mean over members), scored on V2 per regime. python plots/sigma_scale.py M1 M2 .."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
names = sys.argv[1:]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
VX, _ = load('valid'); G = [v2] + [v2[reg[v2] == g] for g in range(4)]
SP = np.zeros((len(U), L, 2), np.float32); SS = np.zeros_like(SP)
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); nb = ck['cfg']['dist']
    bins = (m.m1 / (m.m0 + 1e-4)).float()   # not used; need bin centres
    for i in range(0, len(v2), 32):
        idx = v2[i:i + 32]; x = torch.from_numpy(np.asarray(VX[idx])).cuda().float(); st = None; P, S = [], []
        with torch.no_grad():
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): o, st = m(x[:, t:t + 5000], st)
                o = o.float(); pr = o[..., 2:].reshape(*o.shape[:2], 2, nb).softmax(-1)
                ctr = torch.sign(m.m1) * m.m0 if False else m.m1 / (m.m0 + 1e-4)       # per-bin value E[y]-like: m1/m0 ratio gives bin mean for |y|>0 bins
                mean = (pr * ctr).sum(-1); var = (pr * ctr ** 2).sum(-1) - mean ** 2
                P.append(o[..., :2]); S.append(var.clamp_min(1e-6).sqrt())
        SP[idx] += torch.cat(P, 1).cpu().numpy(); SS[idx] += torch.cat(S, 1).cpu().numpy()
    del m; torch.cuda.empty_cache()
K = len(names); P = SP / K; S0 = np.nan_to_num(SS / K, nan=1.0, posinf=1.0); S = np.maximum(S0, np.percentile(S0[S0 > 0], 5)); print("sigma pct 5/50/95", np.percentile(S, [5, 50, 95]))
for k in (0.0, 0.1, 0.25, 0.5):
    Q = P / (S ** k) if k else P; Q = Q * (np.abs(P).mean() / np.abs(Q).mean())
    q = [wp(g, Q) for g in G]; print(f'k {k:+.2f}: V2 {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
