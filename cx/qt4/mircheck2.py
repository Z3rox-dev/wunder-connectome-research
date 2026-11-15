"""MirrorT on rows NOT comparable as integers (fp16): volume rows with extreme-bin columns, and r2.  Relative error of rank volumes: |vol(mirrored bid) - vol(original ask)| / max(vol, 1), decoded with qtd_v4."""
import numpy as np, sys, torch
exec(open('/workspace/cx/qt4/mircheck.py').read().split("X = np.load")[0])
X = np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'); un = np.load('/workspace/cx/data/train_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1); MT = MirrorT(sys.argv[1] if len(sys.argv) > 1 else '/workspace/cx/runs/mirror_tabs.pt')
for r in range(4):
    idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, 15).astype(int)]; E = {'body': [], 'tail lo': [], 'tail hi': []}
    for s in idx:
        x = np.asarray(X[s, ::4], np.float32); y = MT(torch.from_numpy(x)[None], torch.tensor([r]))[0].numpy().astype(np.float64); x = x.astype(np.float64)
        for lo, bb in ((22, 0), (74, 2)):
            for a, b, ba, bm in ((lo + 11, lo, bb + 1, bb), (lo, lo + 11, bb, bb + 1)):      # original side a -> mirrored side b
                vo, _ = vol(x[:, a:a + 11], r, ba); vm, _ = vol(y[:, b:b + 11], r, bm); P = ndtr(np.r_['1', x[:, a:a + 11], y[:, b:b + 11]]) * 99
                rel = (np.abs(vm - vo) / np.maximum(np.abs(vo), 1)).max(1); low = (P < 1).any(1); high = (P > 98).any(1)
                E['body'].append(rel[~low & ~high]); E['tail lo'].append(rel[low & ~high]); E['tail hi'].append(rel[high & ~low])
    out = []
    for k, v in E.items():
        v = np.concatenate(v)
        out.append(f'{k}: rows {len(v)} rel.err median {np.median(v):.2e} 99% {np.quantile(v, .99):.2e} share>1% {np.mean(v > .01):.4f}' if len(v) else f'{k}: no rows')
    print(f'train r{r}: ' + ' | '.join(out), flush=True)
