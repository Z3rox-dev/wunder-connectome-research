"""r0, honest V2: age-gated mixes of the minGRU students with a WorldLOB student trained on the same teacher (TQU).
Cell weights are fixed simple rules (no fitting) + a 2-fold cross-fit of a single fresh-cell share to show the rule is not tuned on the test rows."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
names = ["STQU_s96", "STQU_s197", "STQU_s300", "STW5T_s96_amp", "STW2C_s96", "STW3T_s96", "STW4T_s96", "TQU", "CT4F"]
names = [n for n in names if os.path.exists(PRED + n + ".npy")]; K = len(names); ix = {n: i for i, n in enumerate(names)}
MOM = moments(names); S = sel(0, V2); ids = np.flatnonzero(S)
def score(W, seqs=ids, cw=None):      # W (NC, K) cell-dependent mix
    tot = np.zeros((2, 3, 3))
    for cc in range(NC):
        Am = agg(MOM, seqs, [cc], cw); T = np.zeros((3, K + 2)); T[0, :K] = W[cc]; T[1, K] = 1; T[2, K + 1] = 1; tot += np.einsum("ai,kij,bj->kab", T, Am, T)
    return corr(tot, np.array([1.0]))
def mk(d):      # d: list of dicts per cell
    W = np.zeros((NC, K))
    for c in range(NC):
        for n, v in d[c].items(): W[c, ix[n]] = v
    return W
def boot(Wa, Wb, n=400):
    rng = np.random.RandomState(0); out = []
    for _ in range(n):
        ii = ids[rng.randint(0, len(ids), len(ids))]; out.append(score(Wa, ii) - score(Wb, ii))
    return np.std(out)
pair = [{"STQU_s96": .5, "STQU_s197": .5}] * 5; W_pair = mk(pair)
QW = [1, 1, 1, 3, 5]
print("r0 V2 honest, %d sequences. cells %s" % (len(ids), CELLN))
print("%-70s %7s %7s   delta vs pair (boot sd)" % ("", "all", "quietW"))
def show(nm, d):
    W = mk(d); print("%-70s %.4f  %.4f   %+.4f (%.4f)" % (nm, score(W), score(W, cw=QW), score(W) - score(W_pair), boot(W, W_pair)))
show("minGRU pair (s96 + s197)", pair)
show("single minGRU s96", [{"STQU_s96": 1.0}] * 5)
show("minGRU trio", [{"STQU_s96": 1 / 3, "STQU_s197": 1 / 3, "STQU_s300": 1 / 3}] * 5)
for wl in ("STW5T_s96_amp", "STW2C_s96", "STW3T_s96", "STW4T_s96"):
    if wl not in ix: continue
    for sh in (0.3, 0.5):
        show("pair + %s share %.1f in cells 0-100, pair alone beyond" % (wl, sh), [{"STQU_s96": .5 * (1 - sh), "STQU_s197": .5 * (1 - sh), wl: sh}] * 2 + [{"STQU_s96": .5, "STQU_s197": .5}] * 3)
    show("ONE minGRU (s96) + %s 50/50 in cells 0-100, minGRU alone beyond" % wl, [{"STQU_s96": .5, wl: .5}] * 2 + [{"STQU_s96": 1.0}] * 3)
    show("pair + %s share .35 in ALL cells (no gate)" % wl, [{"STQU_s96": .325, "STQU_s197": .325, wl: .35}] * 5)
# cross-fit of the fresh-cell share (one number) by sequence halves
wl = "STW5T_s96_amp"
if wl in ix:
    rng = np.random.RandomState(3); perm = rng.permutation(len(ids)); h = [ids[perm[:len(ids) // 2]], ids[perm[len(ids) // 2:]]]; grid = np.linspace(0, 0.8, 9); res = []
    for a, b in ((0, 1), (1, 0)):
        best = max(grid, key=lambda g: score(mk([{"STQU_s96": .5 * (1 - g), "STQU_s197": .5 * (1 - g), wl: g}] * 2 + [{"STQU_s96": .5, "STQU_s197": .5}] * 3), h[a]))
        res.append((best, score(mk([{"STQU_s96": .5 * (1 - best), "STQU_s197": .5 * (1 - best), wl: best}] * 2 + [{"STQU_s96": .5, "STQU_s197": .5}] * 3), h[b]) - score(W_pair, h[b])))
    print("cross-fit fresh-cell share of %s: chosen %s, out-of-fold gains over the pair %s" % (wl, [r[0] for r in res], ["%+.4f" % r[1] for r in res]))
for t in ("TQU", "CT4F"):
    if t in ix: show("teacher " + t, [{t: 1.0}] * 5)
