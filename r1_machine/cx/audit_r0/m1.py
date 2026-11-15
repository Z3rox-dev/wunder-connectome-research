import numpy as np, sys, torch
sys.path.insert(0, "/workspace/cx")
torch.set_num_threads(6)
from fbm import *
np.set_printoptions(linewidth=250, precision=4, suppress=True)
X = np.load(D + "valid_x.npy", mmap_mode="r"); Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r"); AG = age_all()
r0 = np.flatnonzero(RV == 0); r0v2 = np.intersect1d(r0, V2); print("r0 seqs valid", len(r0), "V2", len(r0v2), "all regs", np.bincount(RV))
EDGES = [-1.9, -1.4, -1.0, -0.7, -0.45, -0.2, -1e-6, 1e-6, 0.2, 0.45, 0.7, 1.0, 1.4, 1.9]
ys = []; ms = []; ags = []; yall_abs = 0.0; nrow = 0; nsc = 0; cellrows = np.zeros(5); cellsc = np.zeros(5); cellw = np.zeros(5); cellw_all = np.zeros(5)
for s in r0:
    y = np.asarray(Y[s]).astype(np.float32); m = np.asarray(M[s]).copy(); m[:WARM] = False; a = np.asarray(AG[s])
    c = np.digitize(a, EDG); ok = np.arange(L) >= WARM
    ay = np.abs(np.clip(y, -2, 2)).sum(1)
    for k in range(5):
        cellrows[k] += (ok & (c == k)).sum(); cellsc[k] += (m & (c == k)).sum(); cellw[k] += ay[m & (c == k)].sum(); cellw_all[k] += ay[ok & (c == k)].sum()
    ys.append(y[m]); ags.append(a[m]); nrow += ok.sum(); nsc += m.sum()
y = np.concatenate(ys); ag = np.concatenate(ags)
print("rows", nrow, "scored", nsc, "share", nsc / nrow)
print("cells", CELLN); print("row share by cell", cellrows / cellrows.sum()); print("scored-row share", cellsc / cellsc.sum()); print("P(scored|cell)", cellsc / cellrows)
print("metric weight share (scored)", cellw / cellw.sum()); print("sum|y| unscored / scored per cell", (cellw_all - cellw) / cellw)
tw = cellw + 0.1 * cellw_all   # training label weight with floor 0.1 and TRUE mask: |y|*(0.1+m)
print("training label-weight share by cell (floor .1, true mask)", tw / tw.sum(), " share of label weight on UNSCORED rows", 0.1 * (cellw_all - cellw).sum() / tw.sum())
u = y / 0.125; print("max |u - round(u)|", np.abs(u - np.rint(u)).max(), "raw y range", y.min(), y.max())
ui = np.rint(np.clip(y, -2, 2) / 0.125).astype(int)
for k in (0, 1):
    w = np.abs(np.clip(y[:, k], -2, 2)); v = ui[:, k]; tot = w.sum()
    print(f"-- target {k}: P(y=0) {np.mean(v == 0):.4f}  mean|y| scored {w.mean():.4f}  share of rows with raw |y|>2: {np.mean(np.abs(y[:, k]) > 2):.5f}")
    sh = np.array([w[v == j].sum() / tot for j in range(-16, 17)]); cnt = np.array([np.mean(v == j) for j in range(-16, 17)])
    print("  units  ", np.arange(-16, 17)); print("  w share", (sh * 100).round(2)); print("  rowfreq", (cnt * 100).round(2))
    # EDGES bins
    yc = np.clip(y[:, k], -2, 2); b = np.digitize(yc, EDGES, right=True)   # same as torch.bucketize(right=False)
    line = []
    for j in range(15):
        sel = b == j; vals = np.unique(v[sel]); line.append((j, list(vals), round(100 * w[sel].sum() / tot, 2)))
    print("  EDGES bins (bin, label units inside, % weight):", line)
    mw = sum(l[2] for l in line if len(l[1]) > 1); print("  weight in bins merging >1 label value: %.2f%%" % mw)
    # quantisation ceiling: oracle bin -> E[|y|y]/E[|y|] of the bin (in-sample centres, scored rows)
    def ceil(bins, nbn):
        m1 = np.array([(np.abs(yc[bins == j]) * yc[bins == j]).mean() if (bins == j).any() else 0 for j in range(nbn)]); m0 = np.array([np.abs(yc[bins == j]).mean() if (bins == j).any() else 1 for j in range(nbn)])
        p = (m1 / np.maximum(m0, 1e-9))[bins]; ww = np.abs(yc); my = (ww * yc).sum() / ww.sum(); mp = (ww * p).sum() / ww.sum()
        return ((ww * (yc - my) * (p - mp)).sum() / np.sqrt((ww * (yc - my) ** 2).sum() * (ww * (p - mp) ** 2).sum()))
    print("  oracle-bin ceiling EDGES15: %.5f" % ceil(b, 15))
    e25 = [kk + 0.5 for kk in range(-12, 12)]; b25 = np.digitize(yc / 0.125, e25, right=True)
    print("  tick1 nb25: weight in tail bins (|u|>=12): %.2f%%  rows %.3f%%   oracle-bin ceiling: %.5f" % (100 * w[np.abs(v) >= 12].sum() / tot, 100 * np.mean(np.abs(v) >= 12), ceil(b25, 25)))
    print("  weight at |u|=16 (clip): %.2f%%   |u|>=8: %.2f%%  |u|<=3: %.2f%%" % (100 * w[np.abs(v) >= 16].sum() / tot, 100 * w[np.abs(v) >= 8].sum() / tot, 100 * w[np.abs(v) <= 3].sum() / tot))
