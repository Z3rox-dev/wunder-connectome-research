"""NON-causal mask model: P(is_scored | whole sequence features, targets). Used only to build training weights for the
train set (which has no mask). Trained on valid V1, checked on V2. Never used at inference."""
import numpy as np, torch, torch.nn as nn, sys
from sklearn.metrics import roc_auc_score
from common import *
torch.manual_seed(0); dev = 'cuda'; CH = 2500
use_y = sys.argv[1] == 'y'; tag = sys.argv[2]; fitset = sys.argv[3] if len(sys.argv) > 3 else 'v1'
X, Y = load('train'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
s = np.asarray(X[sp['fit'][:64]]).astype(np.float32); dscale = torch.tensor(1.0 / np.maximum(np.diff(s, axis=1).reshape(-1, NF).std(0), 1e-3)).cuda()
class BiNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(2 * NF + (4 if use_y else 0), 192, 2, batch_first=True, bidirectional=True); self.head = nn.Linear(384, 1)
    def forward(self, x, y):
        d = torch.zeros_like(x); d[:, 1:] = ((x[:, 1:] - x[:, :-1]) * dscale).clamp(-5, 5)
        f = [x, d]
        if use_y: f += [y.clamp(-3, 3), (y != 0).float()]
        return self.head(self.rnn(torch.cat(f, -1))[0])[..., 0]
model = BiNet().to(dev)
tr = sp['v1'] if fitset == 'v1' else (sp['v2'] if fitset == 'v2' else np.arange(1873)); te = sp['v2'] if fitset == 'v1' else sp['v1']
bs = 32; ep = 14; nb = len(tr) // bs * ep
opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=nb * (L // CH), pct_start=0.05)
r = np.random.RandomState(0)
@torch.no_grad()
def pred(XX, YY, idx):
    model.eval(); out = np.zeros((len(idx), L), np.float32)
    for i in range(0, len(idx), 32):
        j = idx[i:i + 32]
        xx = torch.from_numpy(np.asarray(XX[j])).to(dev).float(); yy = torch.from_numpy(np.asarray(YY[j])).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = torch.cat([model(xx[:, c:c + CH], yy[:, c:c + CH]) for c in range(0, L, CH)], 1)
        out[i:i + 32] = torch.sigmoid(o.float()).cpu().numpy()
    return out
for b in range(nb):
    idx = np.sort(r.choice(tr, bs, replace=False))
    x = torch.from_numpy(np.asarray(VX[idx])).to(dev).float(); y = torch.from_numpy(np.asarray(VY[idx])).to(dev); m = torch.from_numpy(np.asarray(VM[idx])).to(dev).float()
    model.train()
    for c in range(0, L, CH):
        with torch.autocast('cuda', dtype=torch.bfloat16): o = model(x[:, c:c + CH], y[:, c:c + CH])
        loss = nn.functional.binary_cross_entropy_with_logits(o.float(), m[:, c:c + CH])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if (b + 1) % (len(tr) // bs * 2) == 0 and fitset != 'all':
        P = pred(VX, VY, te[:300]); mm = np.asarray(VM[te[:300]])
        print(b, round(loss.item(), 4), 'heldout AUC', round(roc_auc_score(mm[:, WARM::5].ravel(), P[:, WARM::5].ravel()), 4), 'BCE', round(float(-(mm[:, WARM:] * np.log(P[:, WARM:] + 1e-6) + (1 - mm[:, WARM:]) * np.log(1 - P[:, WARM:] + 1e-6)).mean()), 4), flush=True)
out = np.lib.format.open_memmap(D + f'train_pm_{tag}.npy', mode='w+', dtype=np.float16, shape=(len(X), L))
for i in range(0, len(X), 256):
    idx = np.arange(i, min(i + 256, len(X))); out[idx] = pred(X, Y, idx)
out.flush(); print('mean p train', float(np.asarray(out[::50]).astype(np.float32).mean()), 'valid frac', float(np.asarray(VM).mean()))
