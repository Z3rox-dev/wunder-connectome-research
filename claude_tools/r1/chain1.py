"""end->start chain links between sequences: last row of A vs first row of B (book columns of i0 and i1, 88 columns p+v).
for every A: nearest B by L1 distance on the columns; a link = nearest distance far below the second nearest and below a threshold calibrated on consecutive rows inside sequences."""
import numpy as np, sys
D = '/workspace/cx/data/'
Xt = np.load(D + 'train_x.npy', mmap_mode='r'); Xv = np.load(D + 'valid_x.npy', mmap_mode='r')
cols = np.r_[0:44, 52:96]
def ends(X):
    n = X.shape[0]; first = np.stack([np.asarray(X[i, 0]) for i in range(n)]).astype(np.float32); last = np.stack([np.asarray(X[i, 19999]) for i in range(n)]).astype(np.float32)
    return first[:, cols], last[:, cols]
ft, lt = ends(Xt); fv, lv = ends(Xv)
# calibration: distance between consecutive rows inside sequences (rows 9999 -> 10000) 
def consec(X, n=400):
    r = np.random.RandomState(0); ii = r.choice(X.shape[0], n, replace=False)
    a = np.stack([np.asarray(X[i, 9999]) for i in ii]).astype(np.float32)[:, cols]; b = np.stack([np.asarray(X[i, 10000]) for i in ii]).astype(np.float32)[:, cols]
    return np.abs(a - b).mean(1)
ct = consec(Xt); cv = consec(Xv)
print('consecutive-row mean |diff| (88 cols): train median %.4f p90 %.4f p99 %.4f | valid median %.4f p90 %.4f p99 %.4f' % (np.median(ct), np.quantile(ct, .9), np.quantile(ct, .99), np.median(cv), np.quantile(cv, .9), np.quantile(cv, .99)))
import torch
def nn2(last, first, same):
    a = torch.from_numpy(last).cuda(); b = torch.from_numpy(first).cuda(); d1 = np.zeros(len(a), np.float32); d2 = np.zeros(len(a), np.float32); j1 = np.zeros(len(a), np.int64)
    for s in range(0, len(a), 256):
        d = (a[s:s + 256, None, :] - b[None, :, :]).abs().mean(-1)
        if same: d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = 1e9
        v, ix = torch.topk(d, 2, dim=1, largest=False); d1[s:s + 256] = v[:, 0].cpu().numpy(); d2[s:s + 256] = v[:, 1].cpu().numpy(); j1[s:s + 256] = ix[:, 0].cpu().numpy()
    return d1, d2, j1
for name, la, fi, same in (('train end -> train start', lt, ft, True), ('valid end -> valid start', lv, fv, True), ('train end -> valid start', lt, fv, False), ('valid end -> train start', lv, ft, False)):
    d1, d2, j1 = nn2(la, fi, same)
    for thr in (0.05, 0.1, 0.2):
        link = (d1 < thr) & (d2 > 3 * d1)
        print(f'{name}: thr {thr}: links {int(link.sum())} / {len(d1)} = {link.mean():.3f}   (median nearest {np.median(d1):.3f}, second {np.median(d2):.3f})')
    link = (d1 < 0.1) & (d2 > 3 * d1)
    if same:
        # successors unique? in-degree
        tgt = j1[link]; print('   distinct targets', len(np.unique(tgt)), ' of links', int(link.sum()))
        np.save('/dev/shm/fx_chain_%s.npy' % name.split()[0], np.where(link, j1, -1))
