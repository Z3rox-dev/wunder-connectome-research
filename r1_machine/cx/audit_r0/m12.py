"""Plain-bug checks on the PyTorch path of an r0 student (CPU): causality (future rows cannot change past outputs), chunk invariance (chunk 1000 vs one block),
bid/ask swap sanity is NOT expected to hold (i1 of r0 is asymmetric) and is not tested.  Also the label-loss share by regime."""
import os, sys, numpy as np, torch
os.environ["CX_QTD"] = "1"
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
import common
from common import Net
from fbm import *
torch.set_num_threads(6)
ck = torch.load("/workspace/cx/runs_h/STQU_s96.pt", map_location="cpu", weights_only=False); model = Net(ck["dscale"], **ck["cfg"]); model.load_state_dict(ck["sd"]); model.eval()
X = np.load(D + "valid_x.npy", mmap_mode="r"); r0 = np.flatnonzero(RV == 0)[[3, 50, 111, 200]]
x = torch.from_numpy(np.stack([np.asarray(X[s]).astype(np.float32) for s in r0])); model.feat.um.reg_r = torch.zeros(len(r0), dtype=torch.long)
def run(x, ch):
    st = None; o = []
    with torch.no_grad():
        for t in range(0, x.shape[1], ch):
            a, st = model(x[:, t:t + ch], st); o.append(a[..., :2])
    return torch.cat(o, 1)
T = 6000; xa = x[:, :T].clone(); xb = xa.clone(); t_star = 4000; g = torch.Generator().manual_seed(0); perm = torch.randperm(T - t_star, generator=g) + t_star; xb[:, t_star:] = xa[:, perm]
pa = run(xa, 1000); pb = run(xb, 1000)
print("causality: max |out(original) - out(future rows shuffled)| on rows < %d: %.2e ; on rows >= %d: %.3f (must differ)" % (t_star, float((pa[:, :t_star] - pb[:, :t_star]).abs().max()), t_star, float((pa[:, t_star:] - pb[:, t_star:]).abs().max())))
p1 = run(xa, 1000); p2 = run(xa, 6000); p3 = run(xa, 333)
print("chunk invariance: max |chunk 1000 - one block| %.2e ; |chunk 333 - one block| %.2e ; rms pred %.3f" % (float((p1 - p2).abs().max()), float((p3 - p2).abs().max()), float(p2.pow(2).mean().sqrt())))
# label-loss weight per row by regime: E[|y| (0.1 + m)], valid (true mask)
Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r"); tu = np.load(D + "train_unit.npy"); TR = np.argmin(np.abs(tu[:, None] - UN[None]), 1)
lw = []; mw = []
for r in range(4):
    ss = np.flatnonzero(RV == r)[::6][:50]; a = 0.0; b = 0.0; n = 0
    for s in ss:
        y = np.abs(np.clip(np.asarray(Y[s][WARM:]).astype(np.float32), -2, 2)); m = np.asarray(M[s][WARM:]).astype(np.float32); a += (y * (0.1 + m[:, None])).sum(); b += (y * m[:, None]).sum(); n += len(y)
    lw.append(a / n); mw.append(b / n)
lw = np.array(lw); mw = np.array(mw); pool = (np.bincount(TR) / len(TR)) * 10207 + (np.bincount(RV) / len(RV)) * 3 * 1873; pool /= pool.sum(); vs = np.bincount(RV) / len(RV)
print("label-loss weight per row by regime (|y|(0.1+mask)):", lw.round(4), " training pool share:", pool.round(3))
print("share of the label losses by regime in training:", (pool * lw / (pool * lw).sum()).round(3), " | share of the METRIC weight by regime on valid:", (vs * mw / (vs * mw).sum()).round(3))
