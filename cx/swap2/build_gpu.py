"""Role-swap v2, GPU part: pseudo-labels of i1 from the non-causal labeler (overlapping windows, no chunk-border loss) and P(scored) of the swapped
view from the mask model that made train_pm (runs/mask.pt). Outputs data/{name}_swy.npy (N,L,2) fp16, data/{name}_swpm.npy (N,L) fp16.
Also: consistency check (i1 labels change only on rebuilt i1 quote events?) and labeler quality on i0 (valid, scored rows)."""
import numpy as np, torch, sys
sys.path.insert(0, '/workspace/cx'); from common import *
name = sys.argv[1]; dev = 'cuda'
X = np.load(D + f'{name}_x.npy', mmap_mode='r'); SWA = np.load(D + f'{name}_swa.npy', mmap_mode='r'); N = len(X)
class Lab(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.rnn = torch.nn.GRU(104, 256, 2, batch_first=True, bidirectional=True); s.head = torch.nn.Linear(512, 2)
    def forward(s, b):
        d = torch.zeros_like(b); d[:, 1:] = ((b[:, 1:] - b[:, :-1]) * s.ds).clamp(-5, 5)
        return s.head(s.rnn(torch.cat([b, d], -1))[0])
ck = torch.load('runs/labeler.pt'); LAB = Lab().to(dev); LAB.load_state_dict(ck['sd']); LAB.ds = ck['dscale'].to(dev); LAB.eval()
@torch.no_grad()
def lab(xb):       # xb (B,L,52) -> (B,L,2); windows of 2500 rows, keep the central 1700 (margins 400)
    out = torch.zeros(xb.shape[0], L, 2, device=dev); W, K, M = 2500, 1700, 400
    for c in range(0, L, K):
        a0 = max(0, c - M); a1 = min(L, a0 + W); a0 = max(0, a1 - W)
        with torch.autocast('cuda', dtype=torch.bfloat16): o = LAB(xb[:, a0:a1]).float()
        out[:, c:min(c + K, L)] = o[:, c - a0:c - a0 + min(K, L - c)]
    return out.clamp(-CLIP, CLIP)
class SwapView:
    def __getitem__(s, k):
        x = np.asarray(X[k]); a = np.asarray(SWA[k])
        return np.concatenate([x[..., 52:104], x[..., 0:52], x[..., 104:109], a, x[..., 111:112]], -1)
mk = torch.load('runs/mask.pt', weights_only=False); MM = Net(mk['dscale'], **mk['cfg']).to(dev); MM.load_state_dict(mk['sd']); MM.eval()
Y2 = np.lib.format.open_memmap(D + f'{name}_swy.npy', mode='w+', dtype=np.float16, shape=(N, L, 2))
PM = np.lib.format.open_memmap(D + f'{name}_swpm.npy', mode='w+', dtype=np.float16, shape=(N, L))
SV = SwapView(); bs = 32
for i in range(0, N, bs):
    idx = np.arange(i, min(i + bs, N)); x = torch.from_numpy(np.asarray(X[idx])).to(dev).float()
    Y2[idx] = lab(x[..., 52:104]).cpu().numpy().astype(np.float16)
    PM[idx] = torch.sigmoid(torch.from_numpy(predict(MM, SV, idx, bs=bs)[..., 0])).numpy().astype(np.float16)
    if i % 1024 == 0: print(name, i, flush=True)
Y2.flush(); PM.flush()
# checks
ids = np.arange(0, N, max(1, N // 60))[:60]; ch_ev = []; ch_ne = []
for i in ids:
    y = np.asarray(Y2[i]).astype(np.float32); e = np.asarray(SWA[i, :, 1]).astype(np.float32) < -5.19
    dy = np.r_[0, np.abs(np.diff(y, axis=0)).max(1)] > 0.1
    ch_ev.append(dy[e].mean()); ch_ne.append(dy[~e].mean())
print('i1 pseudo-labels: P(|dy|>.1 | rebuilt i1 event) %.3f  P(|dy|>.1 | no event) %.4f' % (np.mean(ch_ev), np.mean(ch_ne)))
pm0 = np.load(D + ('train_pm.npy' if name == 'train' else 'valid_pm_fromv2.npy'), mmap_mode='r')
print('mean P(scored): i0 view %.4f  swapped view %.4f' % (np.asarray(pm0[ids]).astype(np.float32).mean(), np.asarray(PM[ids]).astype(np.float32).mean()))
y2 = np.asarray(Y2[ids]).astype(np.float32); print('pseudo-label std', y2.std((0, 1)).round(3), 'frac 0', (np.abs(y2) < .05).mean().round(3))
if name == 'valid':
    VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits(); idx = sp['v2'][:200]
    P0 = np.concatenate([lab(torch.from_numpy(np.asarray(X[idx[j:j + 32]])).to(dev).float()[..., :52]).cpu().numpy() for j in range(0, len(idx), 32)])
    print('labeler on i0 (V2, overlapping windows): WP scored %.4f' % score(np.asarray(VY[idx]), P0, np.asarray(VM[idx]))[0])
print('GPU_DONE')
