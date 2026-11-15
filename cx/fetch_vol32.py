"""Recover full-precision (float32) i0 volume columns (i0_v0..i0_v21 = X cols 22-43) of train.parquet without storing the 28 GB file:
pass 1 streams the deflated zip member and keeps only the parquet footer; pass 2 streams again and writes only the byte ranges of the
wanted column chunks into a SPARSE copy of the parquet file (holes elsewhere), which pyarrow can then read column-wise.
Output: data/train_v32res.npy (S, L, 22) float16 = float32 value - float16-rounded value (add to train_x[..., 22:44] as float32)."""
import os, sys, zlib, struct, subprocess, time, numpy as np
URL = 'https://files.wundernn.io/wnn_connectome_starterpack.zip'
LHO, CSIZE, USIZE = 2011, 28255367908, 29240219011
SPARSE = '/workspace/cx/data/train_sparse.parquet'
COLS = [f'i0_v{k}' for k in range(22)]

def stream(start, n):
    p = subprocess.Popen(['curl', '-s', '-A', 'Mozilla/5.0', '-r', f'{start}-{start + n - 1}', URL], stdout=subprocess.PIPE, bufsize=1 << 22)
    while True:
        b = p.stdout.read(1 << 22)
        if not b: break
        yield b
    p.wait()

def member_start():
    h = b''.join(stream(LHO, 30)); assert h[:4] == b'PK\x03\x04', h[:4]
    fnl, exl = struct.unpack('<HH', h[26:30]); return LHO + 30 + fnl + exl

def inflate(ranges_cb, keep_tail=0):
    d = zlib.decompressobj(-15); pos = 0; tail = b''; t0 = time.time(); last = 0
    for chunk in stream(member_start(), CSIZE):
        out = d.decompress(chunk)
        if out:
            ranges_cb(pos, out)
            if keep_tail: tail = (tail + out)[-keep_tail:]
            pos += len(out)
        if pos - last > 2e9: last = pos; print(f'  {pos / 1e9:.1f} GB  {pos / 1e6 / (time.time() - t0):.0f} MB/s', flush=True)
    out = d.flush(); ranges_cb(pos, out); pos += len(out)
    if keep_tail: tail = (tail + out)[-keep_tail:]
    assert pos == USIZE, (pos, USIZE); return tail

if not os.path.exists(SPARSE + '.footer_ok'):
    print('pass 1: footer', flush=True)
    tail = inflate(lambda p, b: None, keep_tail=256 << 20)
    with open(SPARSE, 'wb') as f: f.truncate(USIZE); f.seek(USIZE - len(tail)); f.write(tail)
    open(SPARSE + '.footer_ok', 'w').write('ok')
import pyarrow.parquet as pq
md = pq.ParquetFile(SPARSE).metadata; names = [md.schema.column(i).name for i in range(md.num_columns)]; ci = [names.index(c) for c in COLS]
R = []
for g in range(md.num_row_groups):
    rg = md.row_group(g)
    for c in ci:
        cc = rg.column(c); st = cc.dictionary_page_offset if cc.has_dictionary_page and cc.dictionary_page_offset else cc.data_page_offset
        R.append((st, st + cc.total_compressed_size))
R.sort(); print('row groups', md.num_row_groups, 'ranges', len(R), 'bytes GB', sum(b - a for a, b in R) / 1e9, flush=True)
if not os.path.exists(SPARSE + '.cols_ok'):
    print('pass 2: columns', flush=True)
    fd = os.open(SPARSE, os.O_WRONLY); starts = np.array([a for a, b in R]); ends = np.array([b for a, b in R])
    def cb(p, b):
        q = p + len(b); i = np.searchsorted(ends, p, side='right')
        while i < len(R) and starts[i] < q:
            a, e = max(starts[i], p), min(ends[i], q); os.pwrite(fd, b[a - p:e - p], a); i += 1
    inflate(cb); os.close(fd); open(SPARSE + '.cols_ok', 'w').write('ok')
print('build residual', flush=True)
sys.path.insert(0, '/workspace/cx'); from common import D
X = np.load(D + 'train_x.npy', mmap_mode='r'); S, L, _ = X.shape; assert md.num_row_groups == S, (md.num_row_groups, S)
pf = pq.ParquetFile(SPARSE); out = np.lib.format.open_memmap(D + 'train_v32res.npy', mode='w+', dtype=np.float16, shape=(S, L, 22))
bad = 0
for g in range(S):
    v = np.stack([pf.read_row_group(g, columns=[c]).column(0).to_numpy() for c in COLS], 1).astype(np.float32)
    x16 = np.asarray(X[g, :, 22:44]).astype(np.float32)
    if g < 3 or g % 1000 == 0:
        err = np.abs(v.astype(np.float16).astype(np.float32) - x16).max(); print(f'  seq {g}: max |fp16(v32) - train_x| {err:.2e}', flush=True)
        if err > 1e-3: bad += 1
    out[g] = (v - x16).astype(np.float16)
out.flush(); print('DONE bad', bad, flush=True)
