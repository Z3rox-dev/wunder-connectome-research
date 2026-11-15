"""V2 score per tick regime of --period models evaluated with period flag 1 (recent, the default) and 0 (old training period).
Writes the usual /dev/shm/q_NAME.npz (flag 1) and q_NAME@P0.npz (flag 0). usage: python plots/period_eval.py M1 [M2 ...]"""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); import common; from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def wp(ids, P):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
G = [v2] + [v2[reg[v2] == g] for g in range(4)]
for n in sys.argv[1:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    for flag, tag in ((1.0, ''), (0.0, '@P0')):
        f = f'/dev/shm/q_{n}{tag}.npz'
        if os.path.exists(f): P = np.load(f)['v'].astype(np.float32)
        else:
            common.PCONST = flag; P = np.zeros((1873, L, 2), np.float32); P[v2] = predict(m, VX, v2, bs=32); np.savez(f, v=P.astype(np.float16))
        q = [wp(g, P) for g in G]
        print(f'{n + tag:16s} V2 all {q[0]:.4f} | r0 {q[1]:.4f} r1 {q[2]:.4f} r2 {q[3]:.4f} r3 {q[4]:.4f}', flush=True)
