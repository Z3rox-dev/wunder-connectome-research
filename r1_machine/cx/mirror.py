"""Bid/ask mirror of a raw feature row through the exact decoders (11-10).  decode -> swap sides / signs -> re-encode with the other side's rotation and the same per-regime quantile map.
Blocks handled: prices (runs/qpx_v2.pt), trade prices dp (runs/qdp.pt), trade volumes dv (qpx_v2.pt: dvG, dvQ).  Volumes and extras: TODO (need runs/qtd_v2.pt and the extras' semantics).
numpy reference implementation (float64); see mirror_check.py for the tests."""
import numpy as np, torch
from scipy.special import ndtr, ndtri
KN = np.arange(100.0)
class Map:
    """Piecewise-linear quantile map with atoms: knots q (100, non-decreasing) at p = 0..99.  dec: z -> u.  enc: u -> z through an EMPIRICAL table of observed (u, p) pairs (set_obs): a value that was
    observed goes back to exactly its p (atoms sit in the middle of a plateau whose extent the knots do not record); unseen values are interpolated between the neighbouring observed pairs."""
    def __init__(self, q, tol=2e-3):
        self.q = np.asarray(q, np.float64); d = np.diff(self.q); self.tol = tol * np.median(d[d > 1e-9]); self.us = self.q.copy(); self.ps = KN.copy()
    def dec(self, z): return np.interp(ndtr(np.asarray(z, np.float64)) * 99.0, KN, self.q)
    def set_pairs(self, u, z):
        """Empirical inverse from pairs (u, z): u = exact source-space value of an observed column value z (computed from the snapped integer sources when the row decodes to integers)."""
        p = ndtr(np.asarray(z, np.float64).ravel()) * 99.0; u = np.asarray(u, np.float64).ravel(); ok = (p > 1e-7) & (p < 99 - 1e-7); key = np.round(u[ok] / self.tol * 4).astype(np.int64); _, idx = np.unique(key, return_index=True); self.us = u[ok][idx]; self.ps = p[ok][idx]; return self
    def enc(self, u):
        u = np.asarray(u, np.float64); i = np.clip(np.searchsorted(self.us, u), 1, len(self.us) - 1); lo = i - 1; j = np.where(np.abs(u - self.us[lo]) <= np.abs(u - self.us[i]), lo, i)
        near = np.abs(u - self.us[j]) <= .5 * self.tol; p_lin = self.ps[lo] + (u - self.us[lo]) / np.maximum(self.us[i] - self.us[lo], 1e-300) * (self.ps[i] - self.ps[lo]); p = np.where(near, self.ps[j], p_lin)
        return ndtri(np.clip(p / 99.0, 1e-7, 1 - 1e-7))
class Mirror:
    def __init__(self):
        px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); dp = torch.load('/workspace/cx/runs/qdp.pt', weights_only=False)
        self.pm = [Map(px['q'].numpy()[r]) for r in range(4)]; self.A = [px['A0'].numpy(), px['A1'].numpy()]; self.nw = float(px['nw'])
        self.dm = [Map(dp['q'].numpy()[r]) for r in range(4)]; self.Q4 = dp['Q'].numpy(); self.vm = [Map(px['dvG'].numpy()[r]) for r in range(4)]; self.Qv = px['dvQ'].numpy()
        qv = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = np.asarray(qv['L'], np.float64); self.c0 = np.asarray(qv['c0'], np.float64); self.VA = np.asarray(qv['A'], np.float64)      # volumes: n = (G(p) + c0) @ A[block], integer lots
        self.wm = [Map(np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + self.c0[r]) for r in range(4)]; rk = np.asarray(qv['rank']); sg = np.asarray(qv['sign'], np.float64)
        self.vidx = [np.concatenate([[0], rk[sd]]) for sd in (0, 1)]; self.vsgn = [np.concatenate([[1.0 if sd == 0 else -1.0], sg[sd][rk[sd]]]) for sd in (0, 1)]      # per side: sources in the order [echo, rank 1..10] and their signs (echo: bid +, ask -)
    def set_obs(self, X, r):
        """X (N, 112) rows of regime r: builds the empirical inverse tables with exact (lattice) source-space values."""
        up = []; zp = []; ud = []; zd = []; uv = []; zv = []
        for lo in (0, 52):
            mb, ma = self.dec_px(X[:, lo:lo + 22], r); up.append(np.concatenate([self.nw * (mb @ self.A[0]), self.nw * (ma @ self.A[1])], 1)); zp.append(X[:, lo:lo + 22])
            ud.append(self.dec_dp(X[:, lo + 44:lo + 48], r) @ self.Q4.T); zd.append(X[:, lo + 44:lo + 48]); uv.append(self.dec_dv(X[:, lo + 48:lo + 52], r) @ self.Qv.T); zv.append(X[:, lo + 48:lo + 52])
        self.pm[r].set_pairs(np.concatenate(up), np.concatenate(zp)); self.dm[r].set_pairs(np.concatenate(ud), np.concatenate(zd)); self.vm[r].set_pairs(np.concatenate(uv), np.concatenate(zv))
        uw = []; zw = []
        for bi, lo in enumerate((22, 33, 74, 85)): uw.append(self.snap(self.wm[r].dec(X[:, lo:lo + 11]) @ self.VA[bi]) @ self.VA[bi].T); zw.append(X[:, lo:lo + 11])
        self.wm[r].set_pairs(np.concatenate(uw), np.concatenate(zw))
    @staticmethod
    def snap(m, tol=.03): r = np.round(m); return np.where(np.abs(m - r) < tol, r, m)
    def dec_px(self, z22, r): u = self.pm[r].dec(z22) / self.nw; return self.snap(u[..., :11] @ self.A[0].T), self.snap(u[..., 11:] @ self.A[1].T)      # bid, ask sources [echo, 10 distances (negative)]
    def enc_px(self, mb, ma, r): return self.pm[r].enc(np.concatenate([self.nw * (mb @ self.A[0]), self.nw * (ma @ self.A[1])], -1))
    def dec_dp(self, z4, r): return self.snap(self.dm[r].dec(z4) @ self.Q4)
    def enc_dp(self, m, r): return self.dm[r].enc(m @ self.Q4.T)
    def dec_dv(self, z4, r): return self.snap(self.vm[r].dec(z4) @ self.Qv, .02)
    def enc_dv(self, w, r): return self.vm[r].enc(w @ self.Qv.T)
    def dec_vol(self, z11, r, bi):
        """-> (..., 11) = [echo (one-row change of the best volume), volume of rank 1..10] in lots, same convention for bid and ask."""
        n = self.snap(self.wm[r].dec(z11) @ self.VA[bi]); return n[..., self.vidx[bi % 2]] * self.vsgn[bi % 2]
    def enc_vol(self, v, r, bi):
        n = np.zeros_like(v); n[..., self.vidx[bi % 2]] = v * self.vsgn[bi % 2]; return self.wm[r].enc(n @ self.VA[bi].T)
    def mirror(self, x, r):
        """Full bid/ask mirror of rows x (..., 112) of regime r: prices, trades and volumes of both instruments; extras a0-a7 are side-invariant.  Labels: swap (t0, t1)."""
        y = self.mirror_known(x, r)
        for lo, bb, ba in ((22, 0, 1), (74, 2, 3)):
            vb = self.dec_vol(x[..., lo:lo + 11], r, bb); va = self.dec_vol(x[..., lo + 11:lo + 22], r, ba); y[..., lo:lo + 11] = self.enc_vol(va, r, bb); y[..., lo + 11:lo + 22] = self.enc_vol(vb, r, ba)
        return y
    def mirror_known(self, x, r):
        """x (..., 112) one regime r.  Returns a copy with the price and trade blocks of both instruments mirrored (volume blocks and extras left untouched: NOT yet a valid row)."""
        y = np.array(x, np.float64)
        for lo in (0, 52):
            mb, ma = self.dec_px(x[..., lo:lo + 22], r); fl = np.array([-1.0] + [1.0] * 10); y[..., lo:lo + 22] = self.enc_px(ma * fl, mb * fl, r)      # sides swapped, mid echo negated
            m = self.dec_dp(x[..., lo + 44:lo + 48], r); y[..., lo + 44:lo + 48] = self.enc_dp(np.stack([-m[..., 2], -m[..., 3], -m[..., 0], -m[..., 1]], -1), r)
            w = self.dec_dv(x[..., lo + 48:lo + 52], r); y[..., lo + 48:lo + 52] = self.enc_dv(np.stack([w[..., 2], w[..., 3], w[..., 0], w[..., 1]], -1), r)
        return y


class MirrorT(torch.nn.Module):
    """GPU version of Mirror for on-the-fly augmentation (train.py --mirror exact).  Tables: runs/mirror_tabs.pt (qt5/mk_mirror_tabs.py).  forward(x (B,T,112), r (B,)) -> mirrored x (float32); swap (t0, t1) outside."""
    def __init__(self, f='/workspace/cx/runs/mirror_tabs_v4.pt'):      # v4: volume map with the corrected tail widths (mirror_tabs.pt = v3, used by the QDM s300-500 test runs)
        super().__init__(); t = torch.load(f, weights_only=False)
        for k, v in t.items(): self.register_buffer(k, torch.as_tensor(v), persistent=False)
    @staticmethod
    def dec(q, z): P = torch.special.ndtr(z.double()) * 99.0; j = P.floor().clamp(0, 98).long(); return q[j] + (P - j) * (q[j + 1] - q[j])
    @staticmethod
    def snap(m, tol=.03): r = m.round(); return torch.where((m - r).abs() < tol, r, m)
    def enc(self, kind, r, u):
        n = int(getattr(self, kind + '_n')[r]); us = getattr(self, kind + '_us')[r, :n].contiguous(); ps = getattr(self, kind + '_ps')[r, :n]; tol = getattr(self, kind + '_tol')[r]
        i = torch.searchsorted(us, u.contiguous()).clamp(1, n - 1); lo = i - 1; j = torch.where((u - us[lo]).abs() <= (u - us[i]).abs(), lo, i); near = (u - us[j]).abs() <= .5 * tol
        p = torch.where(near, ps[j], ps[lo] + (u - us[lo]) / (us[i] - us[lo]).clamp(min=1e-300) * (ps[i] - ps[lo])); return torch.special.ndtri((p / 99.0).clamp(1e-7, 1 - 1e-7))
    @torch.no_grad()
    def forward(self, x, r):
        y = x.clone(); fl = torch.tensor([-1.0] + [1.0] * 10, dtype=torch.float64, device=x.device)
        for rr in torch.unique(r).tolist():
            s = r == rr; xs = x[s]; o = torch.empty(xs.shape[:-1] + (104,), dtype=torch.float64, device=x.device)
            for lo in (0, 52):
                u = self.dec(self.pq[rr], xs[..., lo:lo + 22]) / self.nw; mb = self.snap(u[..., :11] @ self.pA0.T) * fl; ma = self.snap(u[..., 11:] @ self.pA1.T) * fl
                o[..., lo:lo + 22] = self.enc('p', rr, torch.cat([self.nw * (ma @ self.pA0), self.nw * (mb @ self.pA1)], -1))
                m = self.snap(self.dec(self.dq[rr], xs[..., lo + 44:lo + 48]) @ self.Q4); o[..., lo + 44:lo + 48] = self.enc('d', rr, torch.stack([-m[..., 2], -m[..., 3], -m[..., 0], -m[..., 1]], -1) @ self.Q4.T)
                w = self.snap(self.dec(self.vG[rr], xs[..., lo + 48:lo + 52]) @ self.Qv, .02); o[..., lo + 48:lo + 52] = self.enc('v', rr, torch.stack([w[..., 2], w[..., 3], w[..., 0], w[..., 1]], -1) @ self.Qv.T)
                bb = 0 if lo == 0 else 2; v = [self.snap(self.dec(self.wq[rr], xs[..., lo + 22 + 11 * sd:lo + 33 + 11 * sd]) @ self.VA[bb + sd])[..., self.vidx[sd]] * self.vsgn[sd] for sd in (0, 1)]
                for sd in (0, 1):      # side sd receives the other side's [echo, rank 1..10]
                    n = torch.zeros_like(v[0]); n[..., self.vidx[sd]] = v[1 - sd] * self.vsgn[sd]; o[..., lo + 22 + 11 * sd:lo + 33 + 11 * sd] = self.enc('w', rr, n @ self.VA[bb + sd].T)
            o = o.to(x.dtype); ok = torch.isfinite(o); ys = xs.clone(); ys[..., :104] = torch.where(ok, o, xs[..., :104]); y[s] = ys
        return y


def _rescale(self, x, r, c):
    """Volume-scale augmentation (11-10): every book volume and traded volume of both instruments multiplied by c (B,) (a market with a different lot size); prices, times and labels unchanged."""
    y = x.clone()
    for rr in torch.unique(r).tolist():
        s = r == rr; xs = x[s]; ys = xs.clone(); c2 = (c if c.dim() == 2 else c[:, None].expand(-1, 2))[s].double()      # c (B,) one factor, or (B, 2) = separate factors for i0 and i1
        for lo in (0, 52):
            cc = c2[:, 0 if lo == 0 else 1][:, None, None]
            for sd in (0, 1):
                bb = (0 if lo == 0 else 2) + sd; a = lo + 22 + 11 * sd; n = self.dec(self.wq[rr], xs[..., a:a + 11]) @ self.VA[bb]; o = self.enc('w', rr, (n * cc) @ self.VA[bb].T).to(x.dtype); ys[..., a:a + 11] = torch.where(torch.isfinite(o), o, xs[..., a:a + 11])
            w = self.dec(self.vG[rr], xs[..., lo + 48:lo + 52]) @ self.Qv; o = self.enc('v', rr, (w * cc) @ self.Qv.T).to(x.dtype); ys[..., lo + 48:lo + 52] = torch.where(torch.isfinite(o), o, xs[..., lo + 48:lo + 52])
        y[s] = ys
    return y
MirrorT.rescale = torch.no_grad()(_rescale)
