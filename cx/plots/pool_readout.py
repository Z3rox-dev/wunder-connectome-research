"""TEACHER POOLING of categorical members: current teacher = mean of member point readouts mean_m[N_m/D_m] (N = E[|y|y], D = E[|y|] from each
member's bin distribution). Alternative = readout of the MIXTURE distribution: mean_m N_m / mean_m D_m (members that expect a move get more say
on its direction). Scored on V2 per regime.  python plots/pool_readout.py M1 M2 ..."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
names = sys.argv[1:]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
VX, _ = load('valid'); G = [v2] + [v2[reg[v2] == g] for g in range(4)]
SP = np.zeros((len(U), L, 2), np.float32); SN = np.zeros_like(SP); SD = np.zeros_like(SP); SL = np.zeros_like(SP)
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); nb = ck['cfg']['dist']
    for i in range(0, len(v2), 32):
        idx = v2[i:i + 32]; x = torch.from_numpy(np.asarray(VX[idx])).cuda().float(); st = None; P, N, Dn = [], [], []
        with torch.no_grad():
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): o, st = m(x[:, t:t + 5000], st)
                o = o.float(); pr = o[..., 2:].reshape(*o.shape[:2], 2, nb).softmax(-1)
                P.append(o[..., :2]); N.append((pr * m.m1).sum(-1)); Dn.append((pr * m.m0).sum(-1))
        SP[idx] += torch.cat(P, 1).cpu().numpy(); SN[idx] += torch.cat(N, 1).cpu().numpy(); SD[idx] += torch.cat(Dn, 1).cpu().numpy()
    print('done', n, flush=True); del m; torch.cuda.empty_cache()
K = len(names)
for lab, P in [('mean of readouts (current)', SP / K), ('readout of mixture', SN / (SD + 1e-4 * K))]:
    q = [wp(g, P) for g in G]; print(f'{lab:28s} V2 {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
