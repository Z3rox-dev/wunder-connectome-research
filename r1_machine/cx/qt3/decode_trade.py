"""Exact decode of the trade-VOLUME half of the trade block (columns i0_dv0..3 = 48-51, i1_dv0..3 = 100-103).   [11-10, fork of the main thread]

Generative model (verified, see build_trade_decode.py / dv3.py / dv4.py):
    z_j = Phi^-1( Q_r(u_j) ),   u = Qmix @ w,      j = 0..3
  * Q_r  : ONE 100-quantile map per regime, shared by the 4 dv columns of both instruments (piecewise linear in p = Phi(z)*99, knots at the integers 0..99).
           The value u = 0 (no trade) is an atom covering the knots elo..ehi  ->  rest state p = (elo+ehi)/2  (r0 52.5, r1 50.5, r2 51, r3 50.5).
  * Qmix : orthonormal 4x4, the same for all regimes and for i0 / i1.
  * w    : INTEGER sources (lots)  w = (e, b, f, d)  with the time structure
               e(t) = X1(t),  b(t) = X1(t-1) - X1(t),      f(t) = X2(t),  d(t) = X2(t-1) - X2(t)
           X1, X2 >= 0 = traded volume of the row on the two sides (pair 1 goes with changes of the ASK volume block, pair 2 with the BID block).
Decode:  p = Phi(z)*99 ; k = clip(floor(p), 0, 98) ; u = G_r[k] + (p-k)*(G_r[k+1]-G_r[k]) ; w = u @ Qmix   (w_s = sum_j u_j Qmix[j, s]).
The dp half (columns 44-47 / 96-99) is NOT decoded here (see the report: pooled per-regime map with large atoms, not solved exactly yet)."""
import numpy as np, torch
from scipy.special import ndtr
_T = torch.load('/workspace/cx/qt3/trade_decode.pt', weights_only=False); G = _T['dv']['G'].numpy(); QMIX = _T['dv']['Q'].numpy()
def decode_dv(z4, regime, integer=False):
    """z4: (..., 4) gaussianised dv columns (float32 as on the site), regime: int 0..3 (unit .125/.241/.469/.657).  Returns (..., 4) sources (e, b, f, d) in lots."""
    p = ndtr(np.asarray(z4, np.float64)) * 99.0; k = np.clip(np.floor(p), 0, 98).astype(np.int64); g = G[regime]; u = g[k] + (p - k) * (g[k + 1] - g[k]); w = u @ QMIX
    return np.round(w) if integer else w
def volumes(w):
    """(e, b, f, d) -> (X1(t), X1(t-1), X2(t), X2(t-1)): traded volume of this row and of the previous row, per side."""
    return np.stack([w[..., 0], w[..., 0] + w[..., 1], w[..., 2], w[..., 2] + w[..., 3]], -1)
def decode(z_block, regime):
    """z_block: (..., 8) = [dp0..3, dv0..3] of one instrument.  Returns (..., 4) dv sources (e, b, f, d); the dp columns are not decoded."""
    return decode_dv(np.asarray(z_block)[..., 4:8], regime)
