"""Create 4-fold stratified train folds for CT5_OOF, with all 400 HOLD sequences inside tr_val_0."""
import os
import sys
import numpy as np

sys.path.insert(0, '/workspace/cx')
from common import D, splits

UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
OUTDIR = '/workspace/cx/data/ct5_folds'


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    sp = splits()
    hold = np.sort(sp['hold']).astype(np.int64)
    fit = np.sort(sp['fit']).astype(np.int64)
    all_idx = np.arange(10607, dtype=np.int64)
    assert len(hold) == 400 and len(fit) == 10207
    assert np.array_equal(np.sort(np.concatenate([hold, fit])), all_idx)

    unit = np.load(os.path.join(D, 'train_unit.npy'))
    reg = np.argmin(np.abs(unit[:, None] - UNITS[None]), 1)
    rng = np.random.RandomState(20261114)

    folds = [[] for _ in range(4)]
    for r in range(4):
        tot_r = int((reg == r).sum())
        cnt = [tot_r // 4 + (1 if k < (tot_r % 4) else 0) for k in range(4)]
        h_r = hold[reg[hold] == r]
        f_r = rng.permutation(fit[reg[fit] == r])
        assert len(h_r) <= cnt[0], f'regime {r}: {len(h_r)} > {cnt[0]}'
        need0 = cnt[0] - len(h_r)
        folds[0].append(np.concatenate([h_r, f_r[:need0]]))
        off = need0
        for k in (1, 2, 3):
            folds[k].append(f_r[off:off + cnt[k]])
            off += cnt[k]
        assert off == len(f_r), f'regime {r}: {off} != {len(f_r)}'

    tr_vals = [np.sort(np.concatenate(folds[k])).astype(np.int64) for k in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(np.intersect1d(tr_vals[i], tr_vals[j])) == 0, (i, j)
    union = np.sort(np.concatenate(tr_vals))
    assert np.array_equal(union, all_idx)
    assert np.isin(hold, tr_vals[0]).all()

    for k in range(4):
        val_k = tr_vals[k]
        comp_k = np.setdiff1d(all_idx, val_k).astype(np.int64)
        if k == 0:
            assert not np.isin(hold, comp_k).any()
        assert len(val_k) + len(comp_k) == 10607
        assert len(np.intersect1d(val_k, comp_k)) == 0
        np.save(os.path.join(OUTDIR, f'tr_val_{k}.npy'), val_k)
        np.save(os.path.join(OUTDIR, f'tr_comp_{k}.npy'), comp_k)
        rc = np.bincount(reg[val_k], minlength=4).tolist()
        print(f'fold {k}: val={len(val_k)} comp={len(comp_k)} reg={rc}')
    print('CT5_FOLDS_OK')


if __name__ == '__main__':
    main()
