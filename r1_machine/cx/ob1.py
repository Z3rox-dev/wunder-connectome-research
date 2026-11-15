"""Order-level reconstruction of the i0 book from the EXACT decode of float32 valid rows (integer lots, tick prices): every volume increment at a price level is treated as one order
(add = new order appended to the level's FIFO list; decrease = trade from the front, else cancel of an order of exactly that size, newest first, else partial).
Output: features of the composition of the best levels for the scored rows of /dev/shm/lvl/r{REG}.npz  ->  /dev/shm/lvl/r{REG}_ob.npz ; plus anatomy statistics.
usage: ob1.py REG [NPROC] [NSEQ]"""
import numpy as np, sys, os, time
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); os.chdir('/workspace/cx')
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
from ob0 import load, decode, RV
REG = int(sys.argv[1]); NP = int(sys.argv[2]) if len(sys.argv) > 2 else 16; NSEQ = int(sys.argv[3]) if len(sys.argv) > 3 else 0
L = 20000; HL = (20.0, 100.0, 500.0); DEC = [0.5 ** (1.0 / h) for h in HL]
FN = []
for sd in ('b', 'a'):
    FN += [f'ob_{sd}_n1', f'ob_{sd}_top1', f'ob_{sd}_leg1', f'ob_{sd}_newsz1', f'ob_{sd}_newage1', f'ob_{sd}_oldage1', f'ob_{sd}_lvlage1', f'ob_{sd}_small1', f'ob_{sd}_rt20', f'ob_{sd}_rt100', f'ob_{sd}_rt500',
           f'ob_{sd}_add100', f'ob_{sd}_can100', f'ob_{sd}_trd100', f'ob_{sd}_n2', f'ob_{sd}_top2', f'ob_{sd}_leg2', f'ob_{sd}_lastd', f'ob_{sd}_lastage', f'ob_{sd}_big1', f'ob_{sd}_bigage1']
NS = len(FN) // 2
FN += [f'ob_d_{n[5:]}' for n in FN[:NS]]; NF = len(FN)
MR = None
def work(s):
    global MR
    if MR is None:
        from mirror import Mirror; MR = Mirror()
    x = load(s); d = decode(x, REG, MR); F = np.zeros((L, NF), np.float32); st = np.zeros(12)
    sizes = {}      # anatomy: histogram of round-trip sizes
    for si, (P, V, trd) in enumerate(((d['pb'], np.round(d['vb']).astype(np.int64), np.round(np.maximum(d['sell'], 0)).astype(np.int64)), (d['pa'], np.round(d['va']).astype(np.int64), np.round(np.maximum(d['buy'], 0)).astype(np.int64)))):
        sign = -1 if si == 0 else 1      # bid prices decrease with rank, ask prices increase
        book = {int(P[0, k]): [[int(V[0, k]), -1]] for k in range(10)}; since = {int(P[0, k]): 0 for k in range(10)}      # price -> list of [size, birth row]; -1 = legacy (unknown composition)
        rt = [0.0, 0.0, 0.0]; fl = [0.0, 0.0, 0.0]; lastd = 0.0; lastt = 0; best_since = 0; o = si * NS
        for t in range(L):
            if t > 0:
                for j in range(3): rt[j] *= DEC[j]
                for j in range(3): fl[j] *= DEC[1]
                if P[t, 0] != P[t - 1, 0]: best_since = t
                if (P[t] != P[t - 1]).any() or (V[t] != V[t - 1]).any():
                    cur = {int(P[t, k]): int(V[t, k]) for k in range(10)}; worst_prev = int(P[t - 1, 9]); worst_cur = int(P[t, 9]); tr_left = int(trd[t]); best = int(P[t, 0])
                    for p in [q for q in book if q not in cur]:
                        if sign * (p - worst_cur) <= 0:      # inside the visible range: the level was emptied
                            if p == int(P[t - 1, 0]) and tr_left > 0: fl[2] += min(tr_left, sum(o_[0] for o_ in book[p])); tr_left = max(0, tr_left - sum(o_[0] for o_ in book[p]))
                            st[0] += 1; st[1] += len(book[p]) == 1; del book[p]; since.pop(p, None)
                        else: del book[p]; since.pop(p, None)      # scrolled out of view
                    for k in range(10):
                        p = int(P[t, k]); v = cur[p]; lst = book.get(p)
                        if lst is None:
                            book[p] = [[v, t if sign * (p - worst_prev) <= 0 else -1]]; since[p] = t
                            if k == 0: fl[0] += v; lastd = float(v); lastt = t
                            continue
                        old = sum(o_[0] for o_ in lst); dl = v - old
                        if dl == 0: continue
                        if k == 0: lastd = float(dl); lastt = t
                        if dl > 0:
                            lst.append([dl, t]); st[2] += 1
                            if k == 0: fl[0] += dl
                            continue
                        r = -dl
                        if p == best and tr_left > 0:      # trade consumes from the front
                            take = min(tr_left, r); tr_left -= take; r -= take; fl[2] += take if k == 0 else 0
                            while take > 0 and lst:
                                if lst[0][0] <= take: take -= lst[0][0]; lst.pop(0)
                                else: lst[0][0] -= take; take = 0
                        if r > 0:
                            st[3] += 1
                            if k == 0: fl[1] += r
                            hit = -1
                            for i in range(len(lst) - 1, -1, -1):
                                if lst[i][0] == r: hit = i; break
                            if hit >= 0:
                                st[4] += 1; b0 = lst[hit][1]
                                if b0 >= 0:
                                    st[5] += 1; st[6] += (t - b0) <= 5; sizes[r] = sizes.get(r, 0) + 1
                                    if k == 0:
                                        for j in range(3): rt[j] += 1.0
                                lst.pop(hit)
                            else:      # no order of exactly this size: take from the legacy blob, else from the newest orders
                                for i in range(len(lst)):
                                    if lst[i][1] < 0 and lst[i][0] >= r: lst[i][0] -= r; r = 0; break
                                i = len(lst) - 1
                                while r > 0 and i >= 0:
                                    q = min(lst[i][0], r); lst[i][0] -= q; r -= q; i -= 1
                                book[p] = lst = [o_ for o_ in lst if o_[0] > 0]
                                if not lst: book[p] = [[0, t]]
            # ---- features of the two best levels
            for lv, base in ((0, o), (1, o + 14)):
                lst = book.get(int(P[t, lv])); tot = float(V[t, lv])
                if not lst or tot <= 0:
                    continue
                mx = max(o_[0] for o_ in lst); leg = sum(o_[0] for o_ in lst if o_[1] < 0)
                if lv == 0:
                    new = lst[-1]; births = [o_[1] for o_ in lst if o_[1] >= 0]; bigi = max(range(len(lst)), key=lambda i: lst[i][0])
                    F[t, base:base + 8] = (np.log1p(len(lst)), mx / tot, leg / tot, np.arcsinh(new[0]), np.log1p(t - new[1]) if new[1] >= 0 else 12.0, np.log1p(t - min(births)) if births else 12.0, np.log1p(t - best_since),
                                           sum(1 for o_ in lst if o_[1] >= 0 and o_[0] <= 10 and t - o_[1] <= 200))
                    F[t, base + 19] = np.arcsinh(lst[bigi][0]); F[t, base + 20] = np.log1p(t - lst[bigi][1]) if lst[bigi][1] >= 0 else 12.0
                else:
                    F[t, base:base + 3] = (np.log1p(len(lst)), mx / tot, leg / tot)
            F[t, o + 8:o + 11] = rt; F[t, o + 11:o + 14] = np.arcsinh(fl); F[t, o + 17] = np.arcsinh(lastd); F[t, o + 18] = np.log1p(t - lastt)
    F[:, 2 * NS:] = F[:, :NS] - F[:, NS:2 * NS]
    top = sorted(sizes.items(), key=lambda kv: -kv[1])[:12]
    return s, F, st, top, float(d['odd'].mean())
if __name__ == '__main__':
    from multiprocessing import Pool
    z = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = z['seq']; row = z['row']; us = np.unique(seq)
    if NSEQ: us = us[:NSEQ]
    print(f'r{REG}: {len(us)} sequences, {np.isin(seq, us).sum()} scored rows, {NF} features', flush=True); t0 = time.time()
    OUT = np.zeros((len(seq), NF), np.float32); ST = np.zeros(12); TOP = {}; odd = []
    with Pool(NP) as p:
        for k, (s, F, st, top, od) in enumerate(p.imap_unordered(work, [int(s) for s in us], chunksize=2)):
            i = np.flatnonzero(seq == s); OUT[i] = F[row[i]]; ST += st; odd.append(od)
            for sz, c in top: TOP[sz] = TOP.get(sz, 0) + c
            if k % 50 == 0: print(k, f'{time.time() - t0:.0f}s', flush=True)
    print(f'anatomy: levels emptied {ST[0]:.0f} (single tracked order {ST[1] / max(ST[0], 1):.3f}); adds {ST[2]:.0f}; cancels {ST[3]:.0f}: exact-size match {ST[4] / max(ST[3], 1):.3f}, of a tracked order {ST[5] / max(ST[3], 1):.3f}, born <= 5 rows before {ST[6] / max(ST[5], 1):.3f}; parity failures {np.mean(odd):.5f}')
    print('most frequent round-trip sizes (lots: count): ' + ', '.join(f'{sz}:{c}' for sz, c in sorted(TOP.items(), key=lambda kv: -kv[1])[:20]))
    if not NSEQ: np.savez(f'/dev/shm/lvl/r{REG}_ob.npz', F=OUT, names=np.array(FN)); print('saved', OUT.shape, f'{time.time() - t0:.0f}s')
