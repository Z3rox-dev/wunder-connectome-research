"""Honest Unseen-V2 Student & Hybrid Submission Judge.
Compares standalone WorldLOB2Net students (e.g. STW2R + STW2M) and per-regime hybrids with STQU/STQ0
across all 13 V2 diagnostic slices (V2, r0..r3, r3noc1, c0..c2, r3<20, r3>=20, sm<5, sm>=20),
with per-regime RMS amplitude alignment matching the submission / teacher mixer.
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import D, L, WARM, load, splits, score, FASTSCAN
from agy_exp.eval_wlob import get_pred, seqc, rowc, sc, rv

FASTSCAN[0] = True


def blend_per_regime(base_v, new_v, mix_vec, align_rms=True):
    """Per-regime convex blend (1 - m_r)*base + m_r*new on V2, optionally RMS-aligned per regime."""
    VM2 = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[splits()['v2']]
    VM2[:, :WARM] = False
    rms = lambda v, k: np.sqrt((v[rv == k][VM2[rv == k]] ** 2).mean())
    an = np.array([rms(base_v, k) / max(rms(new_v, k), 1e-8) for k in range(4)], np.float32) if align_rms else np.ones(4, np.float32)
    m = mix_vec[rv][:, None, None]
    out = (1.0 - m) * base_v + m * an[rv][:, None, None] * new_v
    if align_rms:
        rat = np.array([rms(out, k) / max(rms(base_v, k), 1e-8) for k in range(4)], np.float32)
        out = out / rat[rv][:, None, None]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ctl0', default='STQ0_s96,STQ0_s197,STQ0_s300,STQ0_s400', help='Baseline control (RT85 proxy)')
    ap.add_argument('--ctl1', default='STQU_s96,STQU_s197,STQU_s300', help='Current PB control (RT91 proxy)')
    ap.add_argument('--w2r', required=True, help='Comma-separated WLOB2R student checkpoints')
    ap.add_argument('--w2m', default='', help='Comma-separated WLOB2M student checkpoints')
    ap.add_argument('--wr_weight', type=float, default=0.5, help='Weight on WLOB2R inside WLOB2 student ensemble')
    ap.add_argument('--hybrids', default='1,1,1,1;0.5,0.75,0.75,0.75;0.5,0.65,0.65,0.65;0.35,0.6,0.6,0.6;0,0.65,0.65,0.65',
                    help='Semicolon-separated r0,r1,r2,r3 weights on WLOB2 student vs ctl1')
    a = ap.parse_args()

    names = [n for n, _ in seqc] + [n for n, _, _ in rowc]
    print('STUDENT_JUDGE           ' + ' '.join(f'{n:>8s}' for n in names), flush=True)

    def load_ens(spec, label):
        ms = [x for x in spec.split(',') if x]
        ps = [get_pred(m) for m in ms]
        ss = [sc(p) for p in ps]
        for m, s_ in zip(ms, ss):
            print(f'{m:<24s}' + ' '.join(f'{x:8.4f}' for x in s_))
        if len(ms) > 1:
            print(f'{label + " single-mean":<24s}' + ' '.join(f'{x:8.4f}' for x in np.mean(ss, 0)))
        ens = sum(ps) / len(ps)
        s_ens = sc(ens)
        print(f'{label + " ENS":<24s}' + ' '.join(f'{x:8.4f}' for x in s_ens), flush=True)
        return ens, s_ens, np.mean(ss, 0)

    ens0, s0, m0 = (load_ens(a.ctl0, 'CTL0(RT85)') if a.ctl0 else (None, None, None))
    ens1, s1, m1 = load_ens(a.ctl1, 'CTL1(RT91)')
    if s0 is not None:
        print(f'{"CTL1 - CTL0 (ENS)":<24s}' + ' '.join(f'{x:+8.4f}' for x in (s1 - s0)))

    ens_r, sr, mr = load_ens(a.w2r, 'WLOB2R_STU')
    print(f'{"WLOB2R - CTL1 (ENS)":<24s}' + ' '.join(f'{x:+8.4f}' for x in (sr - s1)))

    if a.w2m:
        ens_m, sm, mm = load_ens(a.w2m, 'WLOB2M_STU')
        print(f'{"WLOB2M - CTL1 (ENS)":<24s}' + ' '.join(f'{x:+8.4f}' for x in (sm - s1)))
        ens_w2 = a.wr_weight * ens_r + (1.0 - a.wr_weight) * ens_m
    else:
        ens_w2 = ens_r

    sw2 = sc(ens_w2)
    print('--- COMBINED WLOB2 STUDENT & HYBRIDS ---')
    print(f'{"WLOB2(R+M) PURE":<24s}' + ' '.join(f'{x:8.4f}' for x in sw2))
    print(f'{"   vs CTL1(RT91)":<24s}' + ' '.join(f'{x:+8.4f}' for x in (sw2 - s1)))
    if s0 is not None:
        print(f'{"   vs CTL0(RT85)":<24s}' + ' '.join(f'{x:+8.4f}' for x in (sw2 - s0)))

    for hspec in [h.strip() for h in a.hybrids.split(';') if h.strip()]:
        hv = np.asarray([float(v) for v in hspec.split(',')], np.float32)
        if np.allclose(hv, 1.0):
            continue
        pb = blend_per_regime(ens1, ens_w2, hv, align_rms=True)
        sb = sc(pb)
        lbl = f'HYB[{hspec}]'
        print(f'{lbl:<24s}' + ' '.join(f'{x:8.4f}' for x in sb))
        print(f'{"   vs CTL1(RT91)":<24s}' + ' '.join(f'{x:+8.4f}' for x in (sb - s1)), flush=True)


if __name__ == '__main__':
    main()
