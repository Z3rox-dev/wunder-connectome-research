"""chain structure of train / valid pieces: length histogram vs geometric; and one-piece-gap matching:
calibrate d(A_end, C_start) on true triples A->B->C, then look for chain ends whose best chain start is a confident 'one piece later' match."""
import numpy as np, torch
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657])
cols = np.r_[0:44, 52:96]
for kind in ('train', 'valid'):
    X = np.load(D + kind + '_x.npy', mmap_mode='r'); n = X.shape[0]
    succ = np.load('/dev/shm/fx_chain_%s.npy' % kind); reg = np.argmin(np.abs(np.load(D + kind + '_unit.npy')[:, None] - UN[None]), 1)
    pred = -np.ones(n, np.int64); pred[succ[succ >= 0]] = np.flatnonzero(succ >= 0)
    heads = np.flatnonzero(pred < 0); lens = []
    chain_id = -np.ones(n, np.int64); pos = np.zeros(n, np.int64)
    for ci, h in enumerate(heads):
        k = 0; j = h
        while j >= 0: chain_id[j] = ci; pos[j] = k; k += 1; j = succ[j]
        lens.append(k)
    lens = np.array(lens); q = len(heads) / n
    print(f'\n== {kind}: pieces {n}, chains {len(heads)}, link rate {1 - q:.3f}, same-regime links {np.mean(reg[succ[succ >= 0]] == reg[succ >= 0]):.4f}')
    hist = np.bincount(lens)[1:]; geo = len(heads) * q * (1 - q) ** np.arange(len(hist))
    print('  len:      ' + ' '.join(f'{k:5d}' for k in range(1, min(len(hist), 16) + 1)))
    print('  observed: ' + ' '.join(f'{v:5d}' for v in hist[:16]) + f'   max {lens.max()}')
    print('  geometric:' + ' '.join(f'{v:5.0f}' for v in geo[:16]))
    np.save('/dev/shm/fx_chainid_%s.npy' % kind, np.stack([chain_id, pos]))
    # per regime link rate
    print('  link rate by regime: ' + ' '.join(f'r{r} {np.mean(succ[reg == r] >= 0):.3f} (n {int((reg == r).sum())})' for r in range(4)))
    # one-gap calibration on triples
    first = np.stack([np.asarray(X[i, 0]) for i in range(n)]).astype(np.float32); last = np.stack([np.asarray(X[i, 19999]) for i in range(n)]).astype(np.float32)
    A = np.flatnonzero((succ >= 0)); A = A[succ[succ[A]] >= 0]; C = succ[succ[A]]
    starts_all = np.arange(n)
    for nm, cc in (('all 88 book cols', cols), ('i0 vols', np.r_[22:44]), ('i1 vols', np.r_[74:96]), ('i0+i1 vols', np.r_[22:44, 74:96]), ('i0 prices', np.r_[0:22]), ('extra a0-a7', np.r_[104:112])):
        a = torch.from_numpy(last[:, cc]).cuda(); b = torch.from_numpy(first[:, cc]).cuda(); rk = []
        for s in range(0, len(A), 256):
            ii = A[s:s + 256]; d = (a[ii][:, None, :] - b[None, :, :]).abs().mean(-1)           # (m, n)
            d[torch.from_numpy(reg[ii])[:, None].cuda() != torch.from_numpy(reg)[None, :].cuda()] = 1e9
            dt = d[torch.arange(len(ii)), torch.from_numpy(C[s:s + 256]).cuda()]
            rk.append(((d < dt[:, None]).sum(1)).cpu().numpy())
        rk = np.concatenate(rk)
        print(f'  one-gap rank of the true C among same-regime starts [{nm}]: rank0 {np.mean(rk == 0):.3f}  top5 {np.mean(rk < 5):.3f}  top50 {np.mean(rk < 50):.3f}  median {np.median(rk):.0f}  (triples {len(A)})')
