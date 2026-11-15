"""UnmixQ on r0: how often the 'dominant changed source' one-hot is taken by the echo source (index 0) while a real level source changed;
plus diff-scale mismatch (global dscale vs r0's own change scale) and agreement of /dev/shm/lvl/r0.npz 'spread' with the direct decode."""
import os, sys, numpy as np, torch
os.environ["CX_QTD"] = "1"
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
import common
from fbm import *
torch.set_num_threads(6); np.set_printoptions(linewidth=250, precision=3, suppress=True)
um = common.UnmixQ(variant=1)
X = np.load(D + "valid_x.npy", mmap_mode="r"); r0 = np.flatnonzero(RV == 0)[::8][:40]
x = torch.from_numpy(np.stack([np.asarray(X[s]).astype(np.float32) for s in r0])); um.reg_r = torch.zeros(len(r0), dtype=torch.long)
with torch.no_grad(): f = um(x, x[:, 0])
f = f[:, WARM:].reshape(len(r0), -1, 4, 44).numpy()
inc = f[..., 11:22]; oh = f[..., 22:33]; dom = np.abs(f[..., 33:44]).max(-1)
for b, nm in enumerate(("i0 bid", "i0 ask", "i1 bid", "i1 ask")):
    i = inc[:, :, b]; o = oh[:, :, b]; chg = np.abs(i) > 1e-3; lev_chg = chg[..., 1:].any(-1); echo_chg = chg[..., 0]; win = np.abs(o).argmax(-1); has = (np.abs(o) > 0).any(-1)
    only_echo = echo_chg & ~lev_chg
    print("%s: rows with any change %.3f | a LEVEL source changed %.3f | only the echo source changed %.3f | one-hot = echo %.3f | one-hot = echo although a level source changed: %.3f of level-change rows | mean dominance %.3f | level-change rows with >= 2 level sources changed %.3f" % (
        nm, has.mean(), lev_chg.mean(), only_echo.mean(), (has & (win == 0)).mean(), (lev_chg & has & (win == 0)).sum() / max(lev_chg.sum(), 1), dom[:, :, b][has].mean(), (chg[..., 1:].sum(-1) >= 2).sum() / max(lev_chg.sum(), 1)))
    # size of the increments in units of dsc (asinh scale): median |asinh d| of the echo vs best level when they change
    print("     median |asinh(d/dsc)| when changed: echo %.2f, source1 %.2f, source2 %.2f, others %.2f ; exact-integer lots check: frac(|n|) on source 1 skipped" % (np.median(np.abs(i[..., 0][chg[..., 0]])), np.median(np.abs(i[..., 1][chg[..., 1]])), np.median(np.abs(i[..., 2][chg[..., 2]])), np.median(np.abs(i[..., 3:][chg[..., 3:]]))))
# ---- diff scale: global dscale (first 64 fit sequences, all regimes) vs the r0-only scale
ck = torch.load("/workspace/cx/runs_h/STQU_s96.pt", map_location="cpu", weights_only=False); ds = np.asarray(ck["dscale"])
xr = x.numpy(); d = np.diff(xr, axis=1).reshape(-1, 112); sd0 = d.std(0); grp = [("i0 px", 0, 22), ("i0 vol", 22, 44), ("i0 trades", 44, 52), ("i1 px", 52, 74), ("i1 vol", 74, 96), ("i1 trades", 96, 104), ("extras", 104, 112)]
print("std of scaled diffs on r0 (would be 1.0 with an r0-specific dscale):")
for g, a, b in grp: print("   %-10s mean %.2f  min %.2f  max %.2f" % (g, (sd0[a:b] * ds[a:b]).mean(), (sd0[a:b] * ds[a:b]).min(), (sd0[a:b] * ds[a:b]).max()))
# ---- spread column of the shared feature table vs direct decode
R = np.load("/workspace/cx/audit_r0/rows_r0.npz"); IDX = np.load("/workspace/cx/audit_r0/IDX_STQU_s96.npy"); dd = np.load("/dev/shm/lvl/r0.npz")
key = dd["seq"].astype(np.int64) * 20000 + dd["row"]; mykey = IDX[:, 0].astype(np.int64) * 20000 + IDX[:, 1]; o = np.argsort(key); al = o[np.searchsorted(key[o], mykey)]
sp = dd["F"][al, list(dd["names"]).index("spread")]; ok = R["ok"]
print("r0.npz 'spread' vs direct decode (rows where the direct decode is integer): equal on %.4f ; r0.npz spread quantiles %s ; direct %s ; corr %.3f" % ((sp[ok] == R["ex"][ok]).mean(), np.quantile(sp[ok], [.01, .25, .5, .75, .99]), np.quantile(R["ex"][ok], [.01, .25, .5, .75, .99]), np.corrcoef(sp[ok], R["ex"][ok])[0, 1]))
seqs = np.unique(IDX[:, 0]); eq = np.array([(sp[(IDX[:, 0] == s) & ok] == R["ex"][(IDX[:, 0] == s) & ok]).mean() for s in seqs[:120]])
print("   per-sequence agreement: median %.3f, share of sequences below .9: %.3f, below .5: %.3f" % (np.median(eq), (eq < .9).mean(), (eq < .5).mean()))
