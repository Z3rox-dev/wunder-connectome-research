"""Causal GRU predicting P(is_scored). Trained on valid V1 only; AUC checked on V2; applied to train."""
import numpy as np, torch, time
from sklearn.metrics import roc_auc_score
from common import *
torch.manual_seed(0); dev = 'cuda'
X, Y = load('train'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
s = np.asarray(X[sp['fit'][:64]]).astype(np.float32); dscale = 1.0 / np.maximum(np.diff(s, axis=1).reshape(-1, NF).std(0), 1e-3)
model = Net(dscale, 128, 1, True, 0.0, 'gru', 0, heads=1).to(dev)
v1 = sp['v2']; bs = 32; ep = 12; nb = len(v1) // bs * ep; chunk = 2000
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=nb * (L // chunk), pct_start=0.05)
r = np.random.RandomState(0)
def auc():
    idx = sp['v1']; P = predict(model, VX, idx)[..., 0]; m = np.asarray(VM[idx])
    return roc_auc_score(m[:, WARM::5].ravel(), P[:, WARM::5].ravel())
for b in range(nb):
    idx = np.sort(r.choice(v1, bs, replace=False))
    x = torch.from_numpy(np.asarray(VX[idx])).to(dev).float(); m = torch.from_numpy(np.asarray(VM[idx])).to(dev).float()
    model.train(); st = None
    for c in range(L // chunk):
        sl = slice(c * chunk, (c + 1) * chunk)
        with torch.autocast('cuda', dtype=torch.bfloat16): o, st = model(x[:, sl], st)
        st = detach(st); loss = torch.nn.functional.binary_cross_entropy_with_logits(o.float()[..., 0], m[:, sl])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if (b + 1) % (len(v1) // bs * 2) == 0: print(b, loss.item(), 'V2 AUC', auc(), flush=True)
torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale), 'runs/mask_v2.pt')
out = np.zeros((1873, L), np.float16)
for i in range(0, 1873, 256):
    idx = np.arange(i, min(i + 256, 1873)); out[idx] = torch.sigmoid(torch.from_numpy(predict(model, VX, idx)[..., 0])).numpy()
np.save(D + 'valid_pm_fromv2.npy', out); print('saved')
