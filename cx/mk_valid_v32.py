"""11-10: valid_v32res.npy (S, L, 30) float16 = float32 parquet value - float16 valid_x value for X cols 22..51 (i0 volumes + trades). Usage: python mk_valid_v32.py OUTDIR"""
import sys, numpy as np, pyarrow.parquet as pq
OUT = sys.argv[1]; I1 = len(sys.argv) > 2 and sys.argv[2] == 'i1'; COLS = [f'i1_v{k}' for k in range(22)] if I1 else [f'i0_v{k}' for k in range(22)] + [f'i0_dp{k}' for k in range(4)] + [f'i0_dv{k}' for k in range(4)]; C0 = 74 if I1 else 22
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); X = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); S, L, _ = X.shape
assert pf.metadata.num_row_groups == S
names = [pf.schema_arrow.names[i] for i in range(len(pf.schema_arrow.names))]; fc = [n for n in names if n.startswith(('i0_', 'i1_', 'a'))]
out = np.lib.format.open_memmap(OUT + ('valid_v32res_i1.npy' if I1 else 'valid_v32res.npy'), mode='w+', dtype=np.float16, shape=(S, L, len(COLS))); bad = 0
for g in range(S):
    t = pf.read_row_group(g, columns=COLS); v = np.stack([t[c].to_numpy() for c in COLS], 1).astype(np.float32); x16 = np.asarray(X[g, :, C0:C0 + len(COLS)]).astype(np.float32)
    err = np.abs(v.astype(np.float16).astype(np.float32) - x16).max(); bad += err > 1e-3
    out[g] = (v - x16).astype(np.float16)
    if g % 500 == 0: print(g, 'max |fp16(v32) - valid_x|', err, flush=True)
out.flush(); print('DONE bad', int(bad), flush=True)
