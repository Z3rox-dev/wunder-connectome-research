"""Future-queue table (oracle of the information horizon): qb-qa and qb,qa at t+k for k in 5,10,20,50,100 on the same r3 scored rows."""
import numpy as np, build
from multiprocessing import Pool
import torch
K = [5, 10, 20, 50, 100]
def one(s):
    if build.um is None:
        build.um = build.Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    x, yt, sp, ev, bid, ask = build.path(s)
    with torch.no_grad(): u = build.um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    qb, qa = -u[:, 4], -u[:, 54]
    m = np.asarray(build.M[s]).astype(bool).copy(); m[:99] = False; r = np.flatnonzero(m)
    out = []
    for k in K:
        j = np.minimum(r + k, len(x) - 1); out += [qb[j] - qa[j], qb[j] - qb[r], qa[j] - qa[r]]
    return np.stack(out, 1).astype(np.float32)
if __name__ == '__main__':
    ids = np.flatnonzero((build.reg == 3) & (build.HALF >= 0))
    with Pool(12) as p: F = np.concatenate(p.map(one, ids, chunksize=2))
    np.save(build.OUT + 'fut.npy', F); print(F.shape)
