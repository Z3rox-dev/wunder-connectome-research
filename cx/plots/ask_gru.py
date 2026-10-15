"""What does the GRU (runs/Q1.pt) keep? (A) how much of its state it rewrites on each kind of row, (B) how long units hold,
(C) score lost when a group of inputs is replaced by the same columns from another sequence."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
idx = splits()['v2'][:160]
x_np = np.asarray(VX[idx], dtype=np.float32); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])
ck = torch.load('/workspace/cx/runs/Q1.pt', weights_only=False); model = Net(ck['dscale'], **ck['cfg']).cuda().eval(); model.load_state_dict(ck['sd'])
H = 128; g = model.rnn
Wiz, Whz = g.weight_ih_l0[H:2 * H], g.weight_hh_l0[H:2 * H]; bz = g.bias_ih_l0[H:2 * H] + g.bias_hh_l0[H:2 * H]
NAMES = ['i0 prezzi book', 'i0 volumi book', 'i0 scambi', 'i1 prezzi book', 'i1 volumi book', 'i1 scambi']; RNG = [(0, 22), (22, 44), (44, 52), (52, 74), (74, 96), (96, 104)]
rew = []; flags = []; zsum = torch.zeros(H, device='cuda', dtype=torch.float64); zq = torch.zeros(H, device='cuda', dtype=torch.float64); nq = 0; n = 0
with torch.no_grad():
    for i in range(0, len(idx), 16):
        x = torch.from_numpy(x_np[i:i + 16]).cuda(); f = model.feat(x); o, _ = g(f)
        hp = torch.cat([torch.zeros_like(o[:, :1]), o[:, :-1]], 1)
        z = torch.sigmoid(f @ Wiz.T + hp @ Whz.T + bz)                 # z = fraction of the old state kept by each unit
        d = x - torch.cat([x[:, :1], x[:, :-1]], 1)
        fl = [(d[..., a:b] != 0).any(-1) for a, b in RNG] + [x[..., c] < -5 for c in (109, 110, 111)]
        fl = torch.stack(fl, -1); quiet = ~fl[..., :6].any(-1)
        rew.append((1 - z).mean(-1)[:, 99:].cpu().numpy()); flags.append(fl[:, 99:].cpu().numpy())
        zsum += z[:, 99:].double().sum((0, 1)); n += z[:, 99:].shape[0] * z[:, 99:].shape[1]
        zq += (z * quiet[..., None]).double().sum((0, 1)); nq += quiet.sum().item()
rew = np.concatenate(rew).ravel(); fl = np.concatenate(flags).reshape(-1, 9)
FN = NAMES + ['a5 = -5.199', 'a6 = -5.199', 'a7 = -5.199']
print(f'(A) frazione media dello stato riscritta a ogni riga: {rew.mean():.3f}')
quiet = ~fl[:, :6].any(1); print(f'    righe in cui book e scambi sono fermi ({quiet.mean():.0%} delle righe): {rew[quiet].mean():.3f}')
for k, nm in enumerate(FN): print(f'    righe con evento "{nm}" ({fl[:, k].mean():.1%}): {rew[fl[:, k]].mean():.3f}')
A = np.c_[fl.astype(np.float64), np.ones(len(fl))]; beta = np.linalg.lstsq(A, rew, rcond=None)[0]
print('    effetto separato di ogni evento (regressione): ' + ', '.join(f'{nm} {b:+.3f}' for nm, b in zip(FN, beta[:-1])) + f', base {beta[-1]:.3f}')
zm = (zsum / n).cpu().numpy(); hl = np.log(0.5) / np.log(np.clip(zm, 1e-6, 1 - 1e-9)); zqm = (zq / nq).cpu().numpy(); hlq = np.log(0.5) / np.log(np.clip(zqm, 1e-6, 1 - 1e-9))
print('(B) per quanto tiene ogni unita (step per dimezzare il contenuto), su 128 unita:')
for nm, v in (('tutte le righe', hl), ('solo righe ferme', hlq)):
    print(f'    {nm}: mediana {np.median(v):.1f} | <2 step: {np.sum(v < 2)}  2-10: {np.sum((v >= 2) & (v < 10))}  10-50: {np.sum((v >= 10) & (v < 50))}  50-200: {np.sum((v >= 50) & (v < 200))}  >200: {np.sum(v >= 200)}')
base = score(y, predict(model, x_np, np.arange(len(idx)), bs=32), m)[0]; print(f'(C) punteggio su queste {len(idx)} sequenze: {base:.4f}')
res = []
for nm, cols in list(zip(NAMES, [list(range(a, b)) for a, b in RNG])) + [(f'a{k}', [104 + k]) for k in range(8)]:
    xs = x_np.copy(); xs[:, :, cols] = np.roll(x_np[:, :, cols], 1, axis=0)      # same columns taken from another sequence
    s = score(y, predict(model, xs, np.arange(len(idx)), bs=32), m)[0]; res.append((nm, base - s)); print(f'    senza "{nm}": {s:.4f}  (perde {base - s:.4f})', flush=True)
np.save('/workspace/cx/plots/ask_gru_perm.npy', np.array(res, dtype=object), allow_pickle=True)
