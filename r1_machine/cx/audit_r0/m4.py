"""Readout-table variants on the frozen logits of the honest r0 students (EDGES-15 heads), V2 r0, + spread statistics.
Tables are estimated on TRAIN r0 sequences only (as train.py / the packer do: all rows >= WARM, unweighted)."""
import numpy as np, sys, os, torch
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
torch.set_num_threads(6)
from fbm import *
from mirror import Mirror
np.set_printoptions(linewidth=250, precision=4, suppress=True)
EDGES = [-1.9, -1.4, -1.0, -0.7, -0.45, -0.2, -1e-6, 1e-6, 0.2, 0.45, 0.7, 1.0, 1.4, 1.9]
A = "/workspace/cx/audit_r0/"
MR = Mirror(); SW = np.load("/workspace/cx/eda2/f4_prevedibilita/spread_w.npy").astype(np.float32)
def states(x):      # x (n, 22) float -> linear sw state 0..3 (as solution.py), exact spread ticks (int), decode ok flag
    lin = np.clip(np.rint(x.astype(np.float32) @ SW[0, :22] + SW[0, 22]).astype(np.int64) - 1, 0, 3)
    mb, ma = MR.dec_px(x.astype(np.float64), 0); db = -mb[:, 1]; da = -ma[:, 1]
    ok = (np.abs(db - np.round(db)) < 1e-3) & (np.abs(da - np.round(da)) < 1e-3)
    return lin, np.round((db + da) / 2).astype(np.int64), ok
# ---------------- train tables
tu = np.load(D + "train_unit.npy"); TR = np.argmin(np.abs(tu[:, None] - UN[None]), 1)
TX = np.load(D + "train_x.npy", mmap_mode="r"); TY = np.load(D + "train_y.npy", mmap_mode="r")
sel = np.flatnonzero(TR == 0)[:300]
ys = []; lins = []; exs = []; oks = []
for s in sel:
    x = np.asarray(TX[s][WARM:, :22]); y = np.clip(np.asarray(TY[s][WARM:]).astype(np.float32), -2, 2); l, e, ok = states(x)
    ys.append(y); lins.append(l); exs.append(e); oks.append(ok)
ys = np.concatenate(ys); lins = np.concatenate(lins); exs = np.concatenate(exs); oks = np.concatenate(oks)
print("train r0 rows", len(ys), " exact decode ok", oks.mean(), " linear state == clip(exact-1,0,3):", (lins == np.clip(exs - 1, 0, 3))[oks].mean())
print("train r0 exact spread distribution (ticks 1..8+), all rows:", np.bincount(np.clip(exs[oks], 0, 9), minlength=10) / oks.sum())
def tab(mask):
    m1 = np.zeros((2, 15)); m0 = np.full((2, 15), 1e-3)
    for k in (0, 1):
        yy = ys[mask, k]; b = np.digitize(yy, EDGES, right=True); cnt = np.maximum(np.bincount(b, minlength=15), 1)
        m1[k] = np.bincount(b, weights=np.abs(yy) * yy, minlength=15) / cnt; mz = np.bincount(b, weights=np.abs(yy), minlength=15) / cnt; m0[k] = np.where(mz > 0, mz, 1e-3)
    return m1, m0
T_r0 = tab(np.ones(len(ys), bool))
T_lin = [tab(lins == s) for s in range(4)]
NS = 8
T_ex = [tab(oks & (np.clip(exs, 1, NS) == s)) for s in range(1, NS + 1)]
print("r0 table ratio m1/m0 t0:", (T_r0[0][0] / T_r0[1][0]))
for s in range(4): print("  lin state", s, "share %.3f" % (lins == s).mean(), "ratio t0:", (T_lin[s][0][0] / T_lin[s][1][0]))
# ---------------- valid rows
X = np.load(D + "valid_x.npy", mmap_mode="r"); Y = np.load(D + "valid_y.npy", mmap_mode="r")
def wc(y, p, w=None):
    y = np.clip(y.astype(np.float64), -2, 2); p = np.clip(p.astype(np.float64), -2, 2); w = np.abs(y) if w is None else np.abs(y) * w; my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum()
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
def sc(y, p): return 0.5 * (wc(y[:, 0], p[:, 0]) + wc(y[:, 1], p[:, 1]))
res = {}
IDX = np.load(A + "IDX_STQU_s96.npy"); seqs = np.unique(IDX[:, 0])
lin_v = np.zeros(len(IDX), np.int64); ex_v = np.zeros(len(IDX), np.int64); ok_v = np.zeros(len(IDX), bool); yv = np.zeros((len(IDX), 2), np.float32)
order = np.argsort(IDX[:, 0], kind="stable")
bounds = np.searchsorted(IDX[order, 0], seqs); bounds = np.append(bounds, len(IDX))
for i, s in enumerate(seqs):
    ii = order[bounds[i]:bounds[i + 1]]; rows = IDX[ii, 1]; x = np.asarray(X[s])[:, :22]; l, e, ok = states(x)
    lin_v[ii] = l[rows]; ex_v[ii] = e[rows]; ok_v[ii] = ok[rows]; yv[ii] = np.asarray(Y[s])[rows]
np.savez(A + "rows_r0.npz", lin=lin_v, ex=ex_v, ok=ok_v, y=yv)
v2 = np.isin(IDX[:, 0], V2); yc = np.clip(yv, -2, 2); w = np.abs(yc).sum(1)
print("\nvalid r0 scored rows", len(IDX), "V2", v2.sum(), " exact decode ok (fp16 inputs)", ok_v.mean(), " linear==exact class", (lin_v == np.clip(ex_v - 1, 0, 3))[ok_v].mean())
print("exact spread (ticks) among SCORED rows:  row share", np.bincount(np.clip(ex_v[ok_v], 0, 9), minlength=10) / ok_v.sum())
print("                                      weight share", np.bincount(np.clip(ex_v[ok_v], 0, 9), weights=w[ok_v], minlength=10) / w[ok_v].sum())
print("weight share with spread >= 2: %.3f  >= 4 (one lumped state in the deployed table): %.3f   >= 5: %.3f" % ((w * (ex_v >= 2))[ok_v].sum() / w[ok_v].sum(), (w * (ex_v >= 4))[ok_v].sum() / w[ok_v].sum(), (w * (ex_v >= 5))[ok_v].sum() / w[ok_v].sum()))
def readout(lg, m1, m0):      # lg (n, 30), tables (n or 1, 2, 15)
    l = lg.reshape(-1, 2, 15).astype(np.float64); l = l - l.max(-1, keepdims=True); pr = np.exp(l); pr /= pr.sum(-1, keepdims=True)
    return (pr * m1).sum(-1) / ((pr * m0).sum(-1) + 1e-4)
out = {}
for n in ("STQU_s96", "STQU_s197"):
    idx2 = np.load(A + "IDX_" + n + ".npy"); assert (idx2 == IDX).all()
    LG = np.load(A + "LG_" + n + ".npy"); ck = torch.load("/workspace/cx/runs_h/" + n + ".pt", map_location="cpu", weights_only=False)
    m1g = ck["sd"]["m1"].double().numpy(); m0g = ck["sd"]["m0"].double().numpy()
    p_tr = readout(LG, m1g[None], m0g[None])
    p_r0 = readout(LG, T_r0[0][None], T_r0[1][None])
    M1 = np.stack([t[0] for t in T_lin]); M0 = np.stack([t[1] for t in T_lin]); p_lin = readout(LG, M1[lin_v], M0[lin_v])
    M1e = np.stack([t[0] for t in T_ex]); M0e = np.stack([t[1] for t in T_ex]); se = np.clip(ex_v, 1, NS) - 1; p_ex = readout(LG, M1e[se], M0e[se]); p_ex = np.where(ok_v[:, None], p_ex, p_r0)
    out[n] = dict(tr=p_tr, r0=p_r0, lin=p_lin, ex=p_ex)
    print("\n%s V2 r0:  trained global table %.5f | r0-only table (tick-3 style) %.5f | deployed-style 4-state linear spread table %.5f | exact spread %d-state table %.5f" % (n, sc(yc[v2], p_tr[v2]), sc(yc[v2], p_r0[v2]), sc(yc[v2], p_lin[v2]), NS, sc(yc[v2], p_ex[v2])))
    print("    corr(trained, deployed-style) %.5f   rms diff / rms pred %.4f" % (np.corrcoef(p_tr[v2].ravel(), p_lin[v2].ravel())[0, 1], np.sqrt(((p_tr - p_lin)[v2] ** 2).mean() / (p_tr[v2] ** 2).mean())))
pair = {k: 0.5 * (out["STQU_s96"][k] + out["STQU_s197"][k]) for k in ("tr", "r0", "lin", "ex")}
print("\nPAIR V2 r0: trained %.5f | r0-only %.5f | 4-state linear %.5f | exact %d-state %.5f | (s96 4-state linear + s197 trained, as deployed) %.5f" % (sc(yc[v2], pair["tr"][v2]), sc(yc[v2], pair["r0"][v2]), sc(yc[v2], pair["lin"][v2]), NS, sc(yc[v2], pair["ex"][v2]), sc(yc[v2], (0.65 * out["STQU_s96"]["lin"] + 0.35 * out["STQU_s197"]["tr"])[v2])))
# paired bootstrap over sequences: 4-state linear minus trained (pair)
sq = IDX[v2, 0]; us = np.unique(sq); si = np.searchsorted(us, sq); rng = np.random.RandomState(0); d = []
def stat(ix, p):      # sufficient statistics per sequence for the weighted Pearson
    r = []
    for k in (0, 1):
        y_ = yc[v2][:, k].astype(np.float64); p_ = np.clip(p[v2][:, k], -2, 2); w_ = np.abs(y_)
        r.append(np.stack([np.bincount(si, weights=v, minlength=len(us)) for v in (w_, w_ * y_, w_ * p_, w_ * y_ * y_, w_ * p_ * p_, w_ * y_ * p_)], 1))
    return r
def cor(S):
    o = []
    for s in S:
        t = s.sum(0); my = t[1] / t[0]; mp = t[2] / t[0]; o.append((t[5] / t[0] - my * mp) / np.sqrt((t[3] / t[0] - my * my) * (t[4] / t[0] - mp * mp)))
    return np.mean(o)
for nm, a_, b_ in (("4-state linear - trained", pair["lin"], pair["tr"]), ("exact - trained", pair["ex"], pair["tr"]), ("r0-only - trained", pair["r0"], pair["tr"])):
    Sa = stat(None, a_); Sb = stat(None, b_); d = []
    for _ in range(300):
        ii = rng.randint(0, len(us), len(us)); d.append(cor([s[ii] for s in Sa]) - cor([s[ii] for s in Sb]))
    print("  %-26s delta %+.5f  boot sd %.5f" % (nm, cor(Sa) - cor(Sb), np.std(d)))
np.savez(A + "pair_preds.npz", tr=pair["tr"].astype(np.float32), lin=pair["lin"].astype(np.float32), ex=pair["ex"].astype(np.float32))
