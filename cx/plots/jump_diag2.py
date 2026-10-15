"""Large-tick regime: which sub-question limits the score? Uses class probabilities of the delivered GRU (Q1) on valid."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.metrics import roc_auc_score
name = sys.argv[1] if len(sys.argv) > 1 else 'Q1'
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
idx = np.flatnonzero(np.abs(UV - 0.657) < 0.03)[::2]                       # every other large-tick valid sequence
ck = torch.load(f'/workspace/cx/runs/{name}.pt', weights_only=False); model = Net(ck['dscale'], **ck['cfg']).cuda().eval(); model.load_state_dict(ck['sd'])
P = []; PR = []
with torch.no_grad():
    for i in range(0, len(idx), 16):
        x = torch.from_numpy(np.asarray(VX[idx[i:i + 16]], dtype=np.float32)).cuda(); st = None; o_ = []
        for t in range(0, L, 5000):
            o, st = model(x[:, t:t + 5000], st); o_.append(o.float())
        o = torch.cat(o_, 1); P.append(o[..., :2].cpu().numpy()); PR.append(o[..., 2:].view(*o.shape[:2], 2, 15).softmax(-1)[:, :, 0].cpu().numpy().astype(np.float16))   # t0 probs
P = np.concatenate(P); PR = np.concatenate(PR).astype(np.float32); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])
m[:, :99] = False
p = P[..., 0][m]; pr = PR[m]; yy = np.clip(y[..., 0][m], -2, 2); k = np.round(y[..., 0][m] / 0.657)
m1, m0 = model.m1[0].cpu().numpy(), model.m0[0].cpu().numpy()               # per-bin E[|y|y], E[|y|]
print(f'{name}: {len(idx)} sequenze, {len(yy)} righe valutate.  punteggio t0 nel regime: {wcorr_np(yy, p):.4f}')
zero = pr[:, 7]; neg = pr[:, :7].sum(1); pos = pr[:, 8:].sum(1); big = pr[:, 0]
nz = k != 0; ng = k < 0
print(f'classi vere: zero {np.mean(k == 0):.3f}  -1 tick {np.mean(k == -1):.3f}  -3 tick {np.mean(k <= -3):.3f}  positivi {np.mean(k > 0):.3f}')
print(f'AUC  "ci sara un movimento" (y!=0):            {roc_auc_score(nz, 1 - zero):.3f}')
print(f'AUC  "direzione" (tra i non-zero, su vs giu):   {roc_auc_score(k[nz] > 0, (pos / (pos + neg + 1e-9))[nz]):.3f}')
print(f'AUC  "perdita grande" (tra i negativi, -3 vs -1): {roc_auc_score(k[ng] <= -3, (big / (neg + 1e-9))[ng]):.3f}')
def readout(q): return (q * m1).sum(1) / ((q * m0).sum(1) + 1e-4)
def oracle(groups):                                                           # model is told which group of bins the truth is in
    b = np.digitize(yy, EDGES); q = np.zeros_like(pr)
    for g in groups:
        g = np.array(g); sel = np.isin(b, g); q[np.ix_(sel, g)] = pr[np.ix_(sel, g)]
    return wcorr_np(yy, readout(q))
Z, N, Pp = [7], list(range(7)), list(range(8, 15))
def oracle_big():                               # told, for every row, whether a loss WOULD be the big one (true answer on losing rows, model-sampled elsewhere)
    b = np.digitize(yy, EDGES); rng = np.random.default_rng(0)
    isbig = np.where(b < 7, b == 0, rng.random(len(b)) < big / (neg + 1e-9)); q = pr.copy()
    q[isbig, 1:7] = 0; q[~isbig, 0] = 0
    return wcorr_np(yy, readout(q))
print(f'punteggio attuale:                                         {wcorr_np(yy, readout(pr)):.4f}')
print(f'se sapesse SE ci sara un movimento (zero vs non zero):     {oracle([Z, N + Pp]):.4f}')
print(f'se sapesse la DIREZIONE (su vs giu):                       {oracle([Pp, N + Z]):.4f}')
print(f'se sapesse, per le perdite, se sara GRANDE (-3) o piccola: {oracle_big():.4f}')

up_or_a = pr[:, 7:].sum(1); kk = np.round(yy / 0.657)
print(f'AUC "prossimo movimento del mid verso l alto" (t0>=0 vs t0<0): {roc_auc_score(kk >= 0, up_or_a):.3f}')
big = np.abs(kk) >= 2; pb = pr[:, 0] + pr[:, 10:].sum(1)
print(f'AUC "il movimento continua" (UP o DOWN vs A o B): {roc_auc_score(big, pb):.3f};  solo tra chi scende (DOWN vs B): {roc_auc_score(big[kk < 0], (pr[:, 0] / (pr[:, :7].sum(1) + 1e-9))[kk < 0]):.3f};  solo tra chi sale (UP vs A): {roc_auc_score(big[kk >= 0], (pr[:, 8:].sum(1) / (pr[:, 7:].sum(1) + 1e-9))[kk >= 0]):.3f}')
print(f'oracolo: nota la direzione del PROSSIMO movimento (A/UP vs B/DOWN): {oracle([list(range(7)), list(range(7, 15))]):.4f}')
print(f'oracolo: noto se il movimento CONTINUA (grande vs piccolo):          {oracle([[0] + list(range(10, 15)), list(range(1, 10))]):.4f}')
