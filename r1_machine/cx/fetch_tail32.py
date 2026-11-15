"""11-10: full-precision (float32) i0 volume + trade columns (X cols 22..51) of train.parquet, streamed from the official zip without storing it
(two passes like fetch_vol32.py), with bounded disk use: in pass 2 each row group is decoded as soon as its column chunks have arrived and its
byte range is hole-punched.  Output: OUT (S, L, 30) float16 = float32 value - float16-rounded value (add to train_x[..., 22:52] as float32; common.V32)."""
import os, sys, zlib, struct, subprocess, time, ctypes, numpy as np
URL = 'https://files.wundernn.io/wnn_connectome_starterpack.zip'
LHO, CSIZE, USIZE = 2011, 28255367908, 29240219011
WD = sys.argv[1] if len(sys.argv) > 1 else '/dev/shm/tmp32/'; os.makedirs(WD, exist_ok=True)
SPARSE = WD + 'train_sparse.parquet'; OUT = WD + 'train_v32res.npy'
if os.environ.get('FETCH', 'i0') == 'i1': COLS = [f'i1_v{k}' for k in range(22)]; C0, C1 = 74, 96; OUT = WD + 'train_v32res_i1.npy'       # second run: i1 volumes (pass 1 is skipped when the footer is already there)
else: COLS = [f'i0_v{k}' for k in range(22)] + [f'i0_dp{k}' for k in range(4)] + [f'i0_dv{k}' for k in range(4)]; C0, C1 = 22, 52
libc = ctypes.CDLL('libc.so.6', use_errno=True); libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]

CH = 128 << 20
def fetch(start, n):
    for attempt in range(8):
        b = subprocess.run(['curl', '-s', '-A', 'Mozilla/5.0', '--max-time', '900', '-r', f'{start}-{start + n - 1}', URL], stdout=subprocess.PIPE).stdout
        if len(b) == n: return b
        print(f'  short read at {start}: {len(b)} of {n}, retry {attempt}', flush=True); time.sleep(5 * (attempt + 1))
    raise RuntimeError('download failed')

def stream(start, n):         # sequential bounded range requests, each validated by length
    off = 0
    while off < n:
        m = min(CH, n - off); yield fetch(start + off, m); off += m

def member_start():
    h = fetch(LHO, 30); assert h[:4] == b'PK\x03\x04', h[:4]
    fnl, exl = struct.unpack('<HH', h[26:30]); return LHO + 30 + fnl + exl

def inflate(ranges_cb, keep_tail=0):
    d = zlib.decompressobj(-15); pos = 0; tail = b''; t0 = time.time(); last = 0; st = member_start(); off = 0
    while off < CSIZE:
        m = min(CH, CSIZE - off)
        for attempt in range(6):
            chunk = fetch(st + off, m); d2 = d.copy()
            try: out = d2.decompress(chunk); d = d2; break
            except zlib.error as e: print(f'  zlib error at compressed offset {off}: {e}; re-downloading (attempt {attempt})', flush=True); time.sleep(5)
        else: raise RuntimeError('corrupt chunk')
        off += m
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
pf = pq.ParquetFile(SPARSE); md = pf.metadata; names = [md.schema.column(i).name for i in range(md.num_columns)]; ci = [names.index(c) for c in COLS]
R = []; G_end = []; G_start = []
for g in range(md.num_row_groups):
    rg = md.row_group(g); rr = []
    for c in ci:
        cc = rg.column(c); st = cc.dictionary_page_offset if cc.has_dictionary_page and cc.dictionary_page_offset else cc.data_page_offset
        rr.append((st, st + cc.total_compressed_size))
    R += rr; G_start.append(min(a for a, b in rr)); G_end.append(max(b for a, b in rr))
R.sort(); print('row groups', md.num_row_groups, 'ranges', len(R), 'bytes GB', sum(b - a for a, b in R) / 1e9, flush=True)
assert all(G_end[g] <= G_start[g + 1] for g in range(len(G_end) - 1)), 'row groups not sequential'
X = np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'); S, L, _ = X.shape; assert md.num_row_groups == S, (md.num_row_groups, S)
out = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.float16, shape=(S, L, C1 - C0))
fd = os.open(SPARSE, os.O_RDWR); starts = np.array([a for a, b in R]); ends = np.array([b for a, b in R]); state = dict(g=0, bad=0)
def flush_groups(q):
    while state['g'] < S and G_end[state['g']] <= q:
        g = state['g']
        v = np.stack([pf.read_row_group(g, columns=[c]).column(0).to_numpy() for c in COLS], 1).astype(np.float32)
        x16 = np.asarray(X[g, :, C0:C1]).astype(np.float32)
        if g < 3 or g % 500 == 0:
            err = np.abs(v.astype(np.float16).astype(np.float32) - x16).max(); print(f'  seq {g}: max |fp16(v32) - train_x| {err:.2e}', flush=True)
            if err > 1e-3: state['bad'] += 1
        out[g] = (v - x16).astype(np.float16)
        r = libc.fallocate(fd, 3, G_start[g], G_end[g] - G_start[g])          # FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE
        if r != 0 and g < 3: print('  punch failed', ctypes.get_errno(), flush=True)
        state['g'] += 1
def cb(p, b):
    q = p + len(b); i = np.searchsorted(ends, p, side='right')
    while i < len(R) and starts[i] < q:
        a, e = max(starts[i], p), min(ends[i], q); os.pwrite(fd, b[a - p:e - p], a); i += 1
    flush_groups(q)
print('pass 2: columns', flush=True)
inflate(cb); flush_groups(USIZE); os.close(fd); out.flush()
print('DONE groups', state['g'], 'bad', state['bad'], flush=True)
