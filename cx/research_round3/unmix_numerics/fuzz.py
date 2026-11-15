"""Input-only adversarial feature parity; no labels, fitting, GPU, or live edits.

50k pairs cover unchanged rows, random changes, saturation, knot neighbors,
and constructed near-ties between two projected order-flow components.
Run only against explicitly identified probe/library hashes after v2 build.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
os.environ['CX_FASTSCAN'] = '0'
import argparse
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace/cx')
SEED = 218113
PER_CASE = 10000
BATCH = 1000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_g(z, block):
    _, _, K, a, b, sl, cum, _ = block
    u = np.clip((z.astype(np.float64)-a)/(b-a)*K, 0, K-1e-4)
    j = np.floor(u).astype(int)
    c = np.arange(11)[None, :]
    return cum[c, j]+(u-j)*sl[c, j]*(b-a)/K


def inverse_g(g, block):
    _, _, K, a, b, sl, cum, _ = block
    z = np.empty_like(g)
    for c in range(11):
        j = np.clip(np.searchsorted(cum[c], g[:, c], side='right')-1, 0, K-1)
        fr = (g[:, c]-cum[c, j])/(sl[c, j]*(b-a)/K)
        z[:, c] = a+(b-a)/K*(j+fr)
    return np.clip(z, a, b).astype(np.float32)


def cases(pool, blocks):
    rng = np.random.default_rng(SEED)
    for kind in ['unchanged', 'random_changes', 'saturation', 'knot_neighbors', 'near_component_ties']:
        prev = pool[rng.integers(len(pool), size=PER_CASE)].copy()
        x = prev.copy()
        if kind == 'unchanged':
            yield kind, x, prev
            continue
        for block_index, block in enumerate(blocks):
            lo, hi, K, a, b, _, _, W = block
            if kind == 'random_changes':
                prev[:, lo:hi] = rng.uniform(a, b, size=(PER_CASE, 11))
                x[:, lo:hi] = rng.uniform(a, b, size=(PER_CASE, 11))
                x[:PER_CASE//2, lo:hi] = prev[:PER_CASE//2, lo:hi]+rng.normal(0, 1e-5, size=(PER_CASE//2, 11))
            elif kind == 'saturation':
                upper = np.float32(a+(b-a)/K*(K-1e-4))
                points = np.array([-10., a, np.nextafter(np.float32(a), -np.inf, dtype=np.float32),
                                   np.nextafter(np.float32(a), np.inf, dtype=np.float32),
                                   np.nextafter(upper, -np.inf, dtype=np.float32), upper,
                                   np.nextafter(upper, np.inf, dtype=np.float32), b, 10.], np.float32)
                prev[:, lo:hi] = rng.choice(points, size=(PER_CASE, 11))
                x[:, lo:hi] = rng.choice(points, size=(PER_CASE, 11))
            elif kind == 'knot_neighbors':
                knots = (a+(b-a)/K*rng.integers(0, K+1, size=(PER_CASE, 11))).astype(np.float32)
                prev[:, lo:hi] = knots
                direction = np.where(rng.integers(0, 2, size=knots.shape), np.inf, -np.inf).astype(np.float32)
                x[:, lo:hi] = np.nextafter(knots, direction)
                x[::2, lo:hi] = np.nextafter(x[::2, lo:hi], direction[::2])
            else:
                # One active block per pair. Requested ties are approximate after
                # input float32 rounding; report actual C/Torch discrete agreement.
                selected = np.arange(block_index*2500, (block_index+1)*2500)
                base = rng.uniform(a*.75, b*.75, size=(len(selected), 11)).astype(np.float32)
                prev[selected, lo:hi] = base
                amp = 10**rng.uniform(-5., -2., size=len(selected))
                ds = np.zeros((len(selected), 11), np.float64)
                i = rng.integers(0, 11, size=len(selected))
                j = (i+rng.integers(1, 11, size=len(selected))) % 11
                sign = rng.choice([-1., 1.], size=(len(selected), 2))
                relative = rng.choice([0., -1e-7, 1e-7, -1e-6, 1e-6, -1e-5, 1e-5], size=len(selected))
                ds[np.arange(len(selected)), i] = sign[:, 0]*amp
                ds[np.arange(len(selected)), j] = sign[:, 1]*amp*(1+relative)
                delta_g = np.linalg.solve(W, ds.T).T
                x[selected, lo:hi] = inverse_g(canonical_g(base, block)+delta_g, block)
        yield kind, x, prev


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-probe-sha256', required=True)
    parser.add_argument('--expected-library-sha256', required=True)
    args = parser.parse_args()
    assert sha(HERE/'probe.py') == args.expected_probe_sha256
    assert sha(HERE/'stable.so') == args.expected_library_sha256
    assert not (HERE/'fuzz_results.json').exists(), 'Preserve prior fixed fuzz result'
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('isolated_unmix_probe', HERE/'probe.py')
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    source = ROOT/'runs/LE8TM_s700_last.pt'
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    model = probe.common.Net(checkpoint['dscale'], **checkpoint['cfg']).eval()
    model.load_state_dict(checkpoint['sd'])
    um = model.feat.um
    assert len(um.blocks) == 4 and all(hi-lo == 11 for _, (lo, hi), _, _, _ in um.blocks)
    packed, header = probe.pack16x(str(source))
    assert header[4] == 1
    Fum = np.ascontiguousarray(packed[0][112+header[-1]:])
    lib = ctypes.CDLL(str(HERE/'stable.so'))
    fn = lib.um_features
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    fn.argtypes = [ptr, ptr, ptr, ptr]
    fn.restype = None
    blocks = []
    for i, (lo, hi), K, a, b in um.blocks:
        blocks.append((lo, hi, K, float(np.float32(a)), float(np.float32(b)),
            getattr(um, f'sl{i}').double().numpy(), getattr(um, f'cum{i}').double().numpy(),
            getattr(um, f'W{i}').double().numpy()))
    # An exact canonical-endpoint check protects against accidentally using v1.
    for block in blocks:
        assert block[3] == float(np.float32(-2.7)) and block[4] == float(np.float32(2.7))
    inputs = [HERE/'probe.py', HERE/'stable.so', HERE/'mgu16x_stable.c', source,
              ROOT/'research_round3/confirmation_hold400/common_frozen.py', Path(__file__)]
    hashes = {str(p): sha(p) for p in inputs}
    protocol = dict(seed=SEED, rows=5*PER_CASE, case_rows=PER_CASE, batch=BATCH,
        dtype='float32 x/prev and stored parameters; canonical float32 endpoints; FP64 interpolation/delta/projection',
        data='Train features only: sequences36:68 first1000 rows provide background rows',
        targets_read=False, training=False, gpu_used=False, production_changed=False,
        mode='Feature API only; independent explicit previous/current pairs, no recurrent-model inference',
        frozen_sha256=hashes, unmix_offset=112+header[-1],
        caveat='Zero mismatches on finite samples is not a universal floating-point equivalence guarantee.')
    (HERE/'fuzz_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    X = np.load(ROOT/'data/train_x.npy', mmap_mode='r')
    pool = np.asarray(X[36:68, :1000], np.float32).reshape(-1, 112)
    ohidx = np.concatenate([np.arange(44*k+22, 44*k+33) for k in range(4)])
    report = dict(protocol=protocol, cases={}, mismatches=[], seconds=None)
    started = time.time()
    with torch.inference_mode():
        for kind, x, prev in cases(pool, blocks):
            diffs, onehot_count, boundary_count, finite = [], 0, 0, True
            unchanged_max = 0.
            for offset in range(0, PER_CASE, BATCH):
                xx, pp = x[offset:offset+BATCH], prev[offset:offset+BATCH]
                expected = probe.stable_forward(um, torch.from_numpy(xx[:, None]), torch.from_numpy(pp)).numpy()[:, 0]
                actual = np.empty_like(expected)
                for row in range(len(xx)):
                    fn(Fum, xx[row], pp[row], actual[row])
                delta = abs(actual.astype(np.float64)-expected)
                diffs.append(delta)
                finite = finite and bool(np.isfinite(actual).all() and np.isfinite(expected).all())
                mismatch = (actual[:, ohidx] != expected[:, ohidx]).any(-1)
                onehot_count += int(mismatch.sum())
                boundary_count += int((abs(expected[:, ohidx]).sum(-1) == 0).sum())
                if kind == 'unchanged':
                    deltaidx = np.concatenate([np.arange(44*k+11, 44*k+44) for k in range(4)])
                    unchanged_max = max(unchanged_max, float(abs(actual[:, deltaidx]).max()), float(abs(expected[:, deltaidx]).max()))
                for row in np.flatnonzero(mismatch)[:max(0, 12-len(report['mismatches']))]:
                    report['mismatches'].append(dict(case=kind, row=int(offset+row),
                        onehot_c=actual[row, ohidx].tolist(), onehot_torch=expected[row, ohidx].tolist(),
                        max_feature_error=float(delta[row].max())))
            dd = np.concatenate(diffs)
            # Shape sensitivity check on 64 fixed pairs per case; no new inputs.
            sample = np.linspace(0, PER_CASE-1, 64, dtype=int)
            batch = probe.stable_forward(um, torch.from_numpy(x[sample, None]), torch.from_numpy(prev[sample])).numpy()[:, 0]
            stream = np.stack([probe.stable_forward(um, torch.from_numpy(x[i:i+1, None]), torch.from_numpy(prev[i:i+1])).numpy()[0, 0] for i in sample])
            item = dict(rows=PER_CASE, max_abs=float(dd.max()), rmse=float(np.sqrt(np.mean(dd*dd))),
                p999=float(np.quantile(dd, .999)), onehot_disagree_rows=onehot_count,
                all_four_blocks_zero_onehot_rows=boundary_count, finite=finite,
                torch_batch_row_max_abs=float(abs(batch-stream).max()),
                torch_batch_row_onehot_disagree=int((batch[:, ohidx] != stream[:, ohidx]).any(-1).sum()))
            if kind == 'unchanged':
                item['delta_onehot_dominance_max_abs'] = unchanged_max
            report['cases'][kind] = item
            print(kind, json.dumps(item), flush=True)
    report['seconds'] = time.time()-started
    report['hashes_unchanged'] = all(sha(p) == digest for p, digest in hashes.items())
    assert report['hashes_unchanged'], 'Inputs changed during fixed feature test'
    report['onehot_disagree_total'] = sum(d['onehot_disagree_rows'] for d in report['cases'].values())
    report['all_finite'] = all(d['finite'] for d in report['cases'].values())
    report['unchanged_exact_zero_delta'] = report['cases']['unchanged']['delta_onehot_dominance_max_abs'] == 0
    (HERE/'fuzz_results.json').write_text(json.dumps(report, indent=2)+'\n')
    print('COMPLETE', report['seconds'], 'onehot disagreements', report['onehot_disagree_total'], flush=True)


if __name__ == '__main__':
    main()
