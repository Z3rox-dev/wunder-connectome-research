"""Mask weights for the MIRRORED world (11-10).  Same non-causal mask model as maskmodel2.py (BiGRU on [x, dx, y]; trained on the REAL valid mask), then applied to
(a) the train set as it is  -> data/train_pm2.npy   (sanity check against data/train_pm.npy),
(b) the mirrored train set (mirror.MirrorT on the fly, targets swapped)  -> data/train_pm2_mir.npy,
(c) the mirrored valid set -> data/valid_pm2_mir.npy  (the real mask of a mirrored valid sequence does not exist).
The selection rule is NOT mirror symmetric (workspace-65, qt4/masksym.py: on r1/r2 scored rows prefer falling prices), so mirrored copies need the rule applied to the mirrored sequence.  usage: python maskmodel2m.py [all|v1]"""
import numpy as np, torch, torch.nn as nn, sys
def roc_auc_score(y, p):      # rank AUC without sklearn (the s2 environment has none)
    y = np.asarray(y).astype(bool); r = np.empty(len(p)); r[np.argsort(p, kind='stable')] = np.arange(1, len(p) + 1); n1 = float(y.sum()); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
from common import *
from mirror import MirrorT
torch.manual_seed(0); dev = 'cuda'; CH = 2500; fitset = sys.argv[1] if len(sys.argv) > 1 else 'all'
X, Y = load('train'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits(); MT = MirrorT().to(dev)
UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); UN = np.array([.125, .241, .469, .657]); RT = np.argmin(np.abs(UT[:, None] - UN[None]), 1); RV = np.argmin(np.abs(UV[:, None] - UN[None]), 1)
s = np.asarray(X[sp['fit'][:64]]).astype(np.float32); dscale = torch.tensor(1.0 / np.maximum(np.diff(s, axis=1).reshape(-1, NF).std(0), 1e-3)).cuda()
class BiNet(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn = nn.GRU(2 * NF + 4, 192, 2, batch_first=True, bidirectional=True); self.head = nn.Linear(384, 1)
    def forward(self, x, y):
        d = torch.zeros_like(x); d[:, 1:] = ((x[:, 1:] - x[:, :-1]) * dscale).clamp(-5, 5); return self.head(self.rnn(torch.cat([x, d, y.clamp(-3, 3), (y != 0).float()], -1))[0])[..., 0]
model = BiNet().to(dev); tr = sp['v1'] if fitset == 'v1' else np.arange(1873); te = sp['v2']
bs = 32; ep = 14; nb = len(tr) // bs * ep; opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=nb * (L // CH), pct_start=0.05); r = np.random.RandomState(0)
@torch.no_grad()
def pred(XX, YY, idx, reg=None):
    model.eval(); out = np.zeros((len(idx), L), np.float32)
    for i in range(0, len(idx), 32):
        j = idx[i:i + 32]; xx = torch.from_numpy(np.asarray(XX[j])).to(dev).float(); yy = torch.from_numpy(np.asarray(YY[j])).to(dev).float()
        if reg is not None: xx = MT(xx, torch.from_numpy(reg[j]).to(dev)).half().float(); yy = yy.flip(-1)
        with torch.autocast('cuda', dtype=torch.bfloat16): o = torch.cat([model(xx[:, c:c + CH], yy[:, c:c + CH]) for c in range(0, L, CH)], 1)
        out[i:i + 32] = torch.sigmoid(o.float()).cpu().numpy()
    return out
for b in range(nb):
    idx = np.sort(r.choice(tr, bs, replace=False)); x = torch.from_numpy(np.asarray(VX[idx])).to(dev).float(); y = torch.from_numpy(np.asarray(VY[idx])).to(dev).float(); m = torch.from_numpy(np.asarray(VM[idx])).to(dev).float(); model.train()
    for c in range(0, L, CH):
        with torch.autocast('cuda', dtype=torch.bfloat16): o = model(x[:, c:c + CH], y[:, c:c + CH])
        loss = nn.functional.binary_cross_entropy_with_logits(o.float(), m[:, c:c + CH]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if (b + 1) % (len(tr) // bs * 2) == 0: print(b, round(loss.item(), 4), flush=True)
i2 = te[:300]; mm = np.asarray(VM[i2]); P = pred(VX, VY, i2); PM = pred(VX, VY, i2, RV); print(f'V2 (in sample if fitset=all): AUC real {roc_auc_score(mm[:, WARM::5].ravel(), P[:, WARM::5].ravel()):.4f} | mean p real {P[:, WARM:].mean():.4f}, mean p mirrored {PM[:, WARM:].mean():.4f}, true rate {mm[:, WARM:].mean():.4f} | corr(p real, p mirrored) {np.corrcoef(P[:, WARM::5].ravel(), PM[:, WARM::5].ravel())[0, 1]:.4f}', flush=True)
for k in range(4): s_ = RV[i2] == k; print(f'   r{k}: mean p real {P[s_][:, WARM:].mean():.4f} mirrored {PM[s_][:, WARM:].mean():.4f} | corr {np.corrcoef(P[s_][:, WARM::5].ravel(), PM[s_][:, WARM::5].ravel())[0, 1]:.4f}')
for name, XX, YY, reg in (('train_pm2', X, Y, None), ('train_pm2_mir', X, Y, RT), ('valid_pm2_mir', VX, VY, RV)):
    out = np.lib.format.open_memmap(D + name + '.npy', mode='w+', dtype=np.float16, shape=(len(XX), L))
    for i in range(0, len(XX), 256): idx = np.arange(i, min(i + 256, len(XX))); out[idx] = pred(XX, YY, idx, reg)
    out.flush(); print(name, 'mean p', float(np.asarray(out[::50]).astype(np.float32).mean()), flush=True)
old = np.load(D + 'train_pm.npy', mmap_mode='r'); new = np.load(D + 'train_pm2.npy', mmap_mode='r'); a = np.asarray(old[::40, WARM::7]).astype(np.float32).ravel(); b_ = np.asarray(new[::40, WARM::7]).astype(np.float32).ravel(); print('train_pm (existing) vs train_pm2: corr', round(float(np.corrcoef(a, b_)[0, 1]), 4), 'means', a.mean(), b_.mean()); print('MASKM_DONE')
