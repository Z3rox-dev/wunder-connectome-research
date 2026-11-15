import numpy as np, sys, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS; from mirror import Mirror
np.set_printoptions(linewidth=250, precision=4, suppress=True); M = Mirror()
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
for R in range(4):
    rd = lambda ss: np.concatenate([np.column_stack([pf.read_row_group(int(s), columns=FEATURE_COLUMNS)[c].to_numpy() for c in FEATURE_COLUMNS]) for s in ss]).astype(np.float64)
    M.set_obs(rd(np.flatnonzero(rv == R)[60:100]), R); X = rd(np.flatnonzero(rv == R)[50:56]); out = [f'r{R} ({len(X)} rows; tables: px {len(M.pm[R].us)}, dp {len(M.dm[R].us)}, dv {len(M.vm[R].us)} values)']
    for name, a, b, dec, enc in (('px', 0, 22, lambda z: M.dec_px(z, R), lambda m: M.enc_px(m[0], m[1], R)), ('dp', 44, 48, lambda z: M.dec_dp(z, R), lambda m: M.enc_dp(m, R)), ('dv', 48, 52, lambda z: M.dec_dv(z, R), lambda m: M.enc_dv(m, R)), ('volB', 22, 33, None, None), ('volA', 33, 44, None, None)):
        for lo in (0, 52):
            bi_ = (2 if lo else 0) + (1 if name == 'volA' else 0)
            if dec is None: dec = lambda z, bi_=bi_: M.dec_vol(z, R, bi_); enc = lambda m, bi_=bi_: M.enc_vol(m, R, bi_)
            z = X[:, lo + a:lo + b]; zr = enc(dec(z)) if not name.startswith('vol') else M.enc_vol(M.dec_vol(z, R, bi_), R, bi_); err = np.abs(zr - z); live = (np.abs(z) < 5.19).all(1); out.append(f'{name} i{lo // 52}: identity |dz| max over rows: 99% {np.quantile(err.max(1)[live], .99):.1e}, rows > 1e-3: {np.mean(err.max(1)[live] > 1e-3):.4f}')
    Y = M.mirror(X, R); Z = M.mirror(Y, R); cols = list(range(104)); live = (np.abs(X[:, cols]) < 5.19).all(1); e2 = np.abs(Z[:, cols] - X[:, cols]).max(1)[live]; out.append(f'mirror twice = identity: rows > 1e-3: {np.mean(e2 > 1e-3):.4f}')
    # in-distribution check: mirrored i0 bid price states vs real i0 bid price states
    real = {tuple(v) for v in np.unique(np.round(X[:, 0:11], 3), axis=0)}; mir, c = np.unique(np.round(Y[:, 0:11], 3), axis=0, return_counts=True); hit = np.array([tuple(v) in real for v in mir]); out.append(f'mirrored bid price states found among real bid states: {c[hit].sum() / c.sum():.4f} of rows ({hit.sum()}/{len(hit)} states)')
    vb = M.dec_vol(X[:, 22:33], R, 0); va = M.dec_vol(X[:, 33:44], R, 1); mb = M.dec_vol(Y[:, 22:33], R, 0); out.append(f'mirrored bid volumes == original ask volumes (all 11 within .03): {np.mean(np.abs(mb - va).max(1) < .03):.4f} | integer rows bid {np.mean(np.abs(vb - np.round(vb)).max(1) < .03):.3f}'); real = {tuple(v) for v in np.unique(np.round(X[:, 22:24], 3), axis=0)}; mir, cc = np.unique(np.round(Y[:, 22:24], 3), axis=0, return_counts=True); out.append(f'median |z| diff of mirrored bid volume cols vs original ask cols (should be large, different rotation) {np.median(np.abs(Y[:, 22:33] - X[:, 33:44])):.2f}; mirrored bid volume col ranges {Y[:, 22:33].min():.2f}..{Y[:, 22:33].max():.2f} vs real {X[:, 22:33].min():.2f}..{X[:, 22:33].max():.2f}')
    print(' | '.join(out), flush=True)
