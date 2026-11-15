"""Do the decoded volumes (in lots) drift between the train period and the valid period?  Per regime: per-sequence median of log2(best volume), log2(depth of 10 levels), for train index bins and for valid."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
X, Y = load('train'); VX, VY = load('valid'); MT = MirrorT().cuda(); UN = np.array([.125, .241, .469, .657])
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); r_ = np.random.RandomState(0)
@torch.no_grad()
def stats(XX, idx, rr):
    out = []
    for i in range(0, len(idx), 16):
        j = idx[i:i + 16]; x = torch.from_numpy(np.asarray(XX[j])[:, 100::10]).cuda().float(); res = []
        for lo in (0, 52):
            bb = 0 if lo == 0 else 2; v = [(MT.dec(MT.wq[rr], x[..., lo + 22 + 11 * sd:lo + 33 + 11 * sd]) @ MT.VA[bb + sd])[..., MT.vidx[sd]] * MT.vsgn[sd] for sd in (0, 1)]
            b1 = (v[0][..., 1].abs().clamp(min=.5).log2() + v[1][..., 1].abs().clamp(min=.5).log2()) / 2; dp = (v[0][..., 1:].abs().sum(-1).clamp(min=1).log2() + v[1][..., 1:].abs().sum(-1).clamp(min=1).log2()) / 2
            res += [b1.median(1).values, dp.median(1).values, b1.mean(1)]
        out.append(torch.stack(res, 1).cpu().numpy())
    return np.concatenate(out)
print('per-sequence medians, then mean over sequences (se).  columns: i0 log2 best | i0 log2 depth10 | i0 mean log2 best | i1 same three')
for k in range(4):
    tk = np.flatnonzero(RT == k); vk = np.flatnonzero(RV == k); nb = 4; print(f'--- r{k}: train n={len(tk)}, valid n={len(vk)}')
    for b in range(nb):
        seg = tk[len(tk) * b // nb:len(tk) * (b + 1) // nb]; idx = np.sort(r_.choice(seg, min(64, len(seg)), replace=False)); s = stats(X, idx, k)
        print(f'train index quartile {b + 1} ({seg[0]:5d}-{seg[-1]:5d}): ' + ' '.join(f'{m:7.3f}({e:.3f})' for m, e in zip(s.mean(0), s.std(0) / np.sqrt(len(s)))), ' sd across seqs', s.std(0).round(2)[:2])
    idx = np.sort(r_.choice(vk, min(128, len(vk)), replace=False)); s = stats(VX, idx, k); print(f'valid                             : ' + ' '.join(f'{m:7.3f}({e:.3f})' for m, e in zip(s.mean(0), s.std(0) / np.sqrt(len(s)))), ' sd across seqs', s.std(0).round(2)[:2])
