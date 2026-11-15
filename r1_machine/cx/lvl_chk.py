import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx'); torch.set_num_threads(8)
from mirror import Mirror
D = '/workspace/cx/data/'; L = 20000
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
X = np.load(D + 'valid_x.npy', mmap_mode='r'); MR = Mirror()
d = torch.load('runs/xdec2_w512.pt', map_location='cpu'); K = int(d['K']); sd = d['sd']; print('K', K, list(sd.keys()))
def xd(h):
    h = torch.from_numpy(h).float()
    for j, li in enumerate((0, 2, 4)): h = torch.nn.functional.gelu(torch.nn.functional.linear(h, sd[f'{li}.weight'].float(), sd[f'{li}.bias'].float()))
    return (torch.nn.functional.linear(h, sd['6.weight'].float(), sd['6.bias'].float()).view(-1, 2, 2 * K + 1).argmax(-1) - K).numpy()
REG = int(sys.argv[1]); seqs = np.flatnonzero(RV == REG)[:int(sys.argv[2])]
tot = 0; dis = 0; nonint = 0; hist = {}
for s in seqs:
    x32 = np.asarray(X[s]).astype(np.float32); x = x32.astype(np.float64)
    mb, ma = MR.dec_px(x[:, :22], REG); eb = mb[:, 0]; ea = ma[:, 0]; db = -mb[:, 1]; da = -ma[:, 1]
    chg = np.zeros(L, bool); chg[1:] = (x32[1:, :22] != x32[:-1, :22]).any(1); rows = np.flatnonzero(chg)
    mv = xd(np.concatenate([x32[rows, :22], x32[rows - 1, :22]], 1))           # (n, 2) = dask, dbid in ticks
    # mirror-derived moves in ticks
    e = np.round(eb); dbr = np.round(db); dar = np.round(da)
    dbid2 = e[rows] - (dbr[rows] - dbr[rows - 1]); dask2 = e[rows] + (dar[rows] - dar[rows - 1])
    quote = (mv != 0).any(1); a6 = x32[rows, 110] < -5
    okm = (dbid2 % 2 == 0) & (dask2 % 2 == 0); same = okm & (dbid2 / 2 == mv[:, 1]) & (dask2 / 2 == mv[:, 0])
    tot += len(rows); dis += int((~same).sum()); nonint += int(((np.abs(eb[rows] - e[rows]) > 1e-6) | (np.abs(db[rows] - dbr[rows]) > 1e-6) | (np.abs(da[rows] - dar[rows]) > 1e-6)).sum())
    for a, b in mv[quote]: hist[(int(a), int(b))] = hist.get((int(a), int(b)), 0) + 1
    if s == seqs[0]:
        bad = np.flatnonzero(~same)[:8]
        print('seq', s, 'change rows', len(rows), 'mlp quote moves', int(quote.sum()), 'a6 rows', int((x32[:, 110] < -5).sum()), 'mlp-quote==a6', float((quote == a6).mean()))
        for i in bad: print('   row', rows[i], 'mlp (dask,dbid)', mv[i], 'mirror dask2,dbid2', dask2[i], dbid2[i], 'echo', eb[rows[i]], ea[rows[i]], 'db', db[rows[i] - 1], db[rows[i]], 'da', da[rows[i] - 1], da[rows[i]])
print(f'r{REG}: price-change rows {tot}, mirror != mlp on {dis} ({dis / tot:.4%}), non-integer decode on change rows {nonint / tot:.4%}')
print('mlp move histogram (dask, dbid):', sorted(hist.items(), key=lambda kv: -kv[1])[:14])
