"""UnmixQ one-hot / dominance on r0 with the OFFICIAL float32 rows (as on the site) vs the fp16 training arrays."""
import os, sys, numpy as np, torch
os.environ["CX_QTD"] = "1"
sys.path.insert(0, "/workspace/cx"); sys.path.insert(0, "/workspace/wnn_connectome_starterpack"); os.chdir("/workspace/cx")
import common, pyarrow.parquet as pq
from utils import FEATURE_COLUMNS
from fbm import *
torch.set_num_threads(6); np.set_printoptions(linewidth=250, precision=3, suppress=True)
um = common.UnmixQ(variant=1)
X = np.load(D + "valid_x.npy", mmap_mode="r"); r0 = np.flatnonzero(RV == 0)[::16][:16]
PF = pq.ParquetFile("/workspace/wnn_connectome_starterpack/datasets/valid.parquet")
def f32(s):
    t = PF.read_row_group(int(s), columns=FEATURE_COLUMNS, use_threads=False); return np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
x32 = torch.from_numpy(np.stack([f32(s) for s in r0])); x16 = torch.from_numpy(np.stack([np.asarray(X[s]).astype(np.float32) for s in r0]))
print("max |fp32 - fp16| over the batch", float((x32 - x16).abs().max()), " rows identical order check corr col0:", float(np.corrcoef(x32[0, :, 0].numpy(), x16[0, :, 0].numpy())[0, 1]))
um.reg_r = torch.zeros(len(r0), dtype=torch.long)
res = {}
for nm, x in (("fp32 (site)", x32), ("fp16 (training)", x16)):
    with torch.no_grad(): f = um(x, x[:, 0])
    f = f[:, WARM:].reshape(len(r0), -1, 4, 44).numpy(); res[nm] = f
    print("==", nm)
    for b, bn in enumerate(("i0 bid", "i0 ask", "i1 bid", "i1 ask")):
        i = f[:, :, b, 11:22]; o = f[:, :, b, 22:33]; dm = np.abs(f[:, :, b, 33:44]).max(-1); chg = np.abs(i) > 1e-3; nlev = chg[..., 1:].sum(-1); lev = nlev > 0; has = (np.abs(o) > 0).any(-1); win = np.abs(o).argmax(-1)
        print("  %s: P(any change) %.3f | #level sources changed: 0: %.3f 1: %.3f 2: %.3f >=3: %.3f | echo changed %.3f | one-hot=echo %.3f, =best(src1) %.3f, =src2 %.3f, deeper %.3f | one-hot=echo on rows where a level changed: %.3f | mean dominance %.3f" % (
            bn, has.mean(), (nlev == 0).mean(), (nlev == 1).mean(), (nlev == 2).mean(), (nlev >= 3).mean(), chg[..., 0].mean(), (has & (win == 0)).mean(), (has & (win == 1)).mean(), (has & (win == 2)).mean(), (has & (win >= 3)).mean(), (lev & has & (win == 0)).sum() / max(lev.sum(), 1), dm[has].mean()))
        if nm.startswith("fp32"):
            # among rows where exactly ONE level source changed and it is NOT source 1: who wins the one-hot?
            one = (nlev == 1) & ~chg[..., 1]; print("       exactly one DEEPER level changed (share %.3f of rows): one-hot on that level %.3f, on the echo %.3f" % (one.mean(), (one & (win >= 2)).sum() / max(one.sum(), 1), (one & (win == 0) & has).sum() / max(one.sum(), 1)))
            b1 = chg[..., 1]; print("       best level (src1) changed (share %.3f): one-hot on src1 %.3f, on the echo %.3f ; echo relaxation rows (echo changed, src1 not) %.3f of rows, of which another level changed too: %.3f" % (b1.mean(), (b1 & (win == 1)).sum() / max(b1.sum(), 1), (b1 & (win == 0)).sum() / max(b1.sum(), 1), (chg[..., 0] & ~b1).mean(), (chg[..., 0] & ~b1 & (chg[..., 2:].any(-1))).sum() / max((chg[..., 0] & ~b1).sum(), 1)))
a = res["fp32 (site)"]; b = res["fp16 (training)"]
for lo, hi, nm in ((0, 11, "levels"), (11, 22, "increments"), (22, 33, "one-hot"), (33, 44, "one-hot*dominance")):
    da = a[..., lo:hi]; db = b[..., lo:hi]; print("train(fp16) vs site(fp32) %-18s: rms diff %.4f  rms value %.4f  share of entries differing by > .05: %.4f" % (nm, np.sqrt(((da - db) ** 2).mean()), np.sqrt((da ** 2).mean()), (np.abs(da - db) > .05).mean()))
