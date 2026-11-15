import numpy as np, sys, torch, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS; from mirror import MirrorT
z = np.load('/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w3/mir_valid.npz'); I = z['idx']; XM = z['x']; MT = MirrorT(); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r') if __import__('os').path.exists('/workspace/cx/data/valid_x.npy') else None
for k in (0, 25, 50, 75):
    s = int(I[k]); R = int(rv[s]); x32 = np.column_stack([pf.read_row_group(s, columns=FEATURE_COLUMNS)[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    y = MT(torch.from_numpy(x32)[None], torch.tensor([R]))[0].numpy(); ref = XM[k].astype(np.float32); d = np.abs(y.astype(np.float16).astype(np.float32) - ref); yy = MT(torch.from_numpy(y)[None], torch.tensor([R]))[0].numpy(); d2 = np.abs(yy - x32)[:, :104]
    x16 = x32.astype(np.float16).astype(np.float32); y16 = MT(torch.from_numpy(x16)[None], torch.tensor([R]))[0].numpy(); d16 = np.abs(y16 - y)[:, :104]
    print(f'r{R} seq {s}: torch (fp32 in) vs numpy reference: rows with |dz| > 2e-3: {np.mean(d.max(1) > 2e-3):.4f} | mirror twice vs original: rows > 2e-3: {np.mean(d2.max(1) > 2e-3):.4f} | fp16 input vs fp32 input: rows > 2e-3: {np.mean(d16.max(1) > 2e-3):.4f}, > 2e-2: {np.mean(d16.max(1) > 2e-2):.4f}, median max {np.median(d16.max(1)):.1e}', flush=True)
