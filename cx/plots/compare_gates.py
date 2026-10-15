"""GRU (A4 = G5_gru256) vs minGRU (A13 = MG8_d192L2_e14): (A) per-unit memory length, (B) state rewrite on quote-change vs quiet rows,
(C) permutation importance of input groups (scored V2 rows). Saves arrays to plots/compare_gates.npz."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
idx = splits()['v2'][:160]; x_np = np.asarray(VX[idx], dtype=np.float32); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); mo = Net(ck['dscale'], **ck['cfg']).cuda().eval(); mo.load_state_dict(ck['sd']); return mo
gru, mg = ld('G5_gru256'), ld('MG8_d192L2_e14')
rates = {}; ev = {}
with torch.no_grad():
    acc = {}
    for i in range(0, len(idx), 16):
        x = torch.from_numpy(x_np[i:i + 16]).cuda(); evt = (x[..., 110] < -5)[:, 99:]
        # GRU: update rate = 1 - z (fraction of state replaced per row)
        f = gru.feat(x); g = gru.rnn; H = g.hidden_size; o, _ = g(f)
        hp = torch.cat([torch.zeros_like(o[:, :1]), o[:, :-1]], 1)
        z = torch.sigmoid(f @ g.weight_ih_l0[H:2 * H].T + hp @ g.weight_hh_l0[H:2 * H].T + g.bias_ih_l0[H:2 * H] + g.bias_hh_l0[H:2 * H])
        layers = [('GRU', (1 - z)[:, 99:])]
        # minGRU: update rate = sigmoid(k)
        r = mg.rnn; h = r.inp(mg.feat(x))
        for l in range(len(r.cells)):
            c = r.cells[l]; k, _ = c.lin(r.n1[l](h).float()).chunk(2, -1); layers.append((f'minGRU L{l + 1}', torch.sigmoid(k)[:, 99:]))
            yv, _ = c(r.n1[l](h)); h = h + yv; h = h + r.mlps[l](r.n2[l](h))
        for nm, u in layers:
            a = acc.setdefault(nm, [0, 0, 0, 0, 0]); u = u.double()
            a[0] += u.sum((0, 1)); a[1] += u.shape[0] * u.shape[1]
            a[2] += (u.mean(-1) * evt).sum().item(); a[3] += evt.sum().item(); a[4] += (u.mean(-1) * ~evt).sum().item()
    for nm, a in acc.items():
        mean_rate = (a[0] / a[1]).cpu().numpy(); rates[nm] = mean_rate; tau = 1 / mean_rate
        nq = a[1] - a[3]; ev[nm] = (a[2] / a[3], a[4] / nq)
        print(f'{nm:10s} memoria per unità (righe): mediana {np.median(tau):6.1f} | 10% {np.percentile(tau, 10):5.1f} | 90% {np.percentile(tau, 90):7.1f} | unità con memoria >200 righe: {(tau > 200).mean() * 100:4.1f}%'
              f' | riscrittura media: al cambio quotazione {ev[nm][0] * 100:5.2f}% vs riga tranquilla {ev[nm][1] * 100:5.2f}%  (x{ev[nm][0] / ev[nm][1]:.1f})')
G = [('i0 prezzi', range(0, 22)), ('i0 volumi', range(22, 44)), ('i0 scambi', range(44, 52)), ('i1 prezzi', range(52, 74)), ('i1 volumi', range(74, 96)), ('i1 scambi', range(96, 104)), ('a0-a4', range(104, 109)), ('a5-a7 timer', range(109, 112))]
imp = {}
for nm, mo in (('GRU', gru), ('minGRU', mg)):
    base = score(y, predict(mo, x_np, np.arange(len(idx)), bs=16), m)[0]; out = []
    for gn, cols in G:
        xs = x_np.copy(); cols = list(cols); xs[:, :, cols] = np.roll(x_np[:, :, cols], 1, axis=0)
        out.append(base - score(y, predict(mo, xs, np.arange(len(idx)), bs=16), m)[0])
    imp[nm] = np.array(out); print(f'{nm:7s} base {base:.4f} | ' + ' | '.join(f'{g} -{v:.3f}' for (g, _), v in zip(G, out)), flush=True)
np.savez('plots/compare_gates.npz', **{f'rate_{k}': v for k, v in rates.items()}, imp_GRU=imp['GRU'], imp_minGRU=imp['minGRU'], groups=np.array([g for g, _ in G]))
