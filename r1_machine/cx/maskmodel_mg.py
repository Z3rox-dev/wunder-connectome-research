"""Causal minGRU predicting P(is_scored), packable by the mgu16x kernel: 2-bin categorical head with m1 = [0, 1], m0 = [1, 1], so the
kernel's readout E[m1]/E[m0] is P(scored) directly. Same encoder as the students (unmix + sside + hier). Trained on valid V1 only;
judged on V2 (AUC and how much scored weight falls below probability thresholds). python maskmodel_mg.py NAME [HID] [EPOCHS]"""
import numpy as np, torch, sys
from sklearn.metrics import roc_auc_score
from common import *
name = sys.argv[1]; hid = int(sys.argv[2]) if len(sys.argv) > 2 else 64; ep = int(sys.argv[3]) if len(sys.argv) > 3 else 12
torch.manual_seed(0); dev = 'cuda'
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
dscale = torch.load('runs/LE8T_s300.pt', weights_only=False, map_location='cpu')['dscale']
model = Net(dscale, hid, 1, True, 0.0, f'mingru-H{hid}', dist=2, unmix=1, sside=48, hier=128).to(dev)
with torch.no_grad(): model.m1.copy_(torch.tensor([[0.0, 1.0], [0.0, 1.0]])); model.m0.fill_(1.0)
v1 = sp['v1']; bs = 32; nb = len(v1) // bs * ep; chunk = 2000
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=nb * (L // chunk), pct_start=0.05)
r = np.random.RandomState(0)
for b in range(nb):
    idx = np.sort(r.choice(v1, bs, replace=False))
    x = torch.from_numpy(np.asarray(VX[idx])).to(dev).float(); m = torch.from_numpy(np.asarray(VM[idx])).to(dev).long()
    model.train(); st = None
    for c in range(L // chunk):
        sl = slice(c * chunk, (c + 1) * chunk)
        with torch.autocast('cuda', dtype=torch.bfloat16): o, st = model(x[:, sl], st)
        st = detach(st); lg = o.float()[..., 2:].reshape(*o.shape[:2], 2, 2)
        loss = sum(torch.nn.functional.cross_entropy(lg[:, WARM if c == 0 else 0:, t].reshape(-1, 2), m[:, sl][:, WARM if c == 0 else 0:].reshape(-1)) for t in range(2))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if (b + 1) % (len(v1) // bs * 3) == 0: print(b, loss.item(), flush=True)
torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale), f'runs/{name}.pt')
v2 = sp['v2']; P = predict(model, VX, v2)[..., 0]; np.save(f'/dev/shm/mq_{name}_v2.npy', P.astype(np.float16))
mm = np.asarray(VM[v2])[:, WARM:].astype(bool); q = P[:, WARM:]; y = np.clip(np.asarray(VY[v2], np.float32)[:, WARM:], -2, 2); w = np.abs(y).sum(-1)
print(f'{name}: V2 AUC {roc_auc_score(mm[:, ::5].ravel(), q[:, ::5].ravel()):.4f}  mean p {q.mean():.4f} vs scored share {mm.mean():.4f}')
for t in [0.005, 0.01, 0.02, 0.03, 0.05]:
    lo = q < t; print(f'p<{t}: rows {lo.mean():.3f}  scored-weight there {(w * mm * lo).sum() / (w * mm).sum():.4f}  all-row weight there {(w * lo).sum() / w.sum():.3f}')
