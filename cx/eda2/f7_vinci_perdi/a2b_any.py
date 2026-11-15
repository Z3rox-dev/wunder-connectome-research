"""Tick grande: value of knowing each latent dimension. Prediction = E[y | bins of model outputs (+ oracle variable)], fit V1 -> test V2 and reverse.
Dimensions: corsa vs tocco, direzione (su/giu), k (ampiezza della corsa)."""
import numpy as np; from lib import *
t = load(); reg = t['reg'].astype(int); typ = t['typ'].astype(int); seq = t['seq'].astype(int)
v1 = np.sort(np.random.RandomState(0).permutation(1873)[:936]); isv1 = np.isin(seq, v1)
import sys; G = reg == int(sys.argv[1])
D = t['p0'] - t['p1']; A = t['p0'] + t['p1']
bD = np.digitize(D, np.quantile(D[G], np.linspace(0, 1, 41)[1:-1])); bA = np.digitize(A, np.quantile(A[G], np.linspace(0, 1, 9)[1:-1]))
isrun = np.isin(typ, [3, 4]).astype(int); dirn = np.where(np.isin(typ, [0, 3]), 1, np.where(np.isin(typ, [1, 4]), 2, 0)); kk = np.minimum(t["k"], 8).astype(int)
def lookup(key):
    P = np.c_[t['p0'], t['p1']].copy()
    for tr, te in ((isv1, ~isv1), (~isv1, isv1)):
        a = G & tr; b = G & te
        u, inv = np.unique(key[G], return_inverse=True); kid = np.full(len(key), -1); kid[G] = inv
        for j in range(2):
            y = np.clip(t[f'y{j}'], -2, 2); w = np.abs(y)
            num = np.bincount(kid[a], weights=w[a] * y[a], minlength=len(u)); den = np.bincount(kid[a], weights=w[a], minlength=len(u))
            # E[|y|y]/E[|y|] readout as in the head
            m = num / np.maximum(den, 1e-9); P[b, j] = m[kid[b]]
    tt = dict(t); tt['p0'], tt['p1'] = P[:, 0], P[:, 1]; return score(tt)
base = score(t)
r0 = lookup(bD * 10 + bA)
print(f'base modello {base:.4f}; tabella su uscite del modello (D,A) {r0:.4f} ({r0-base:+.4f})')
for nm, extra in (('+ oracolo corsa/tocco', isrun), ('+ oracolo direzione', dirn), ('+ oracolo corsa/tocco e direzione', isrun * 3 + dirn), ('+ oracolo k (0=tocco)', kk), ('+ oracolo tutto (classe e k)', kk * 10 + dirn)):
    r = lookup((bD * 10 + bA) * 100 + extra); print(f'  {nm:36s} {r:.4f}  guadagno globale {r - r0:+.4f}')
