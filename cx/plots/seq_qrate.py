"""Per-sequence i0 quote-change rate (share of rows with the a6 sentinel) for all train and valid sequences -> data/train_qrate.npy, data/valid_qrate.npy."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
for tag in ('valid', 'train'):
    XX, _ = load(tag); out = np.zeros(len(XX), np.float32)
    for i in range(0, len(XX), 64):
        blk = np.asarray(XX[i:i + 64, :, 110], np.float32); out[i:i + 64] = (blk < -5).mean(1)
    np.save(D + f'{tag}_qrate.npy', out); print(tag, 'done', flush=True)
UT = np.load(D + 'train_unit.npy'); UV = np.load(D + 'valid_unit.npy'); qt = np.load(D + 'train_qrate.npy'); qv = np.load(D + 'valid_qrate.npy')
for u in (0.125, 0.241, 0.469, 0.657):
    st, sv = np.abs(UT - u) < 0.03, np.abs(UV - u) < 0.03
    print(f'unit {u}: train n {st.sum():5d} rate q25/50/75 {np.percentile(qt[st], [25, 50, 75]).round(3)} share>0.15 {np.mean(qt[st] > 0.15):.3f} | valid n {sv.sum():4d} rate {np.percentile(qv[sv], [25, 50, 75]).round(3)} share>0.15 {np.mean(qv[sv] > 0.15):.3f}')
