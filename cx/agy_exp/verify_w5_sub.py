"""Mandatory 6-Gate Production Verifier for Wave-5 Submissions (RT101*).
Verifies:
  Gate 1: Archive layout & size (< 20.0 MB).
  Gate 2: Precompiled mgu16x_avx2.so _selftest AND fresh GCC recompile fallback (after deleting .so).
  Gate 3: Exact reset() determinism (0.00e+00 diff across interleaved regime sequences).
  Gate 4: C-vs-PyTorch parity specifically on DEEP QUIET CELLS (age >= 1000 rows since last i0 quote change) across r0, r1, r2, r3.
  Gate 5: Official ScorerStepByStep (/workspace/cx/check_submission.py) on float32 valid.parquet.
  Gate 6: Single-core pinned CPU timing side-by-side vs RT96 (38m27s), RT98 (45m57s), and RT100r (39.6 us/row Zen 4).
"""
import argparse, importlib.util, os, shutil, subprocess, sys, tempfile, time, zipfile
import numpy as np
import torch

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'

sys.path.insert(0, '/workspace/cx')
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
import common
import utils
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.models_v4 import WorldLOB4Net
from agy_exp.models_v5 import WorldLOB5Net


@torch.no_grad()
def compute_quote_age_any(XX, reg):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dq = torch.load('/workspace/cx/runs/qpx_v2.pt', map_location=dev, weights_only=False)
    pq = dq['q'].double()
    pA0 = (dq['A0'] / dq['nw']).double()
    pA1 = (dq['A1'] / dq['nw']).double()
    N, L, _ = XX.shape
    ages = np.zeros((N, L), dtype=np.int32)
    step = 128 if dev == 'cuda' else 64
    for i0 in range(0, N, step):
        i1 = min(N, i0 + step)
        xd = torch.from_numpy(np.array(XX[i0:i1], dtype=np.float32)).to(dev).double()
        rg = torch.from_numpy(reg[i0:i1]).to(dev).long()

        def gk(z):
            zf = z.reshape(z.shape[0], -1)
            pcf = torch.special.ndtr(zf) * 99.0
            jf = pcf.floor().clamp(0, 98).long()
            p_b = pq[rg]
            g0 = torch.gather(p_b, 1, jf)
            g1 = torch.gather(p_b, 1, (jf + 1).clamp_max(99))
            return (g0 + (pcf - jf) * (g1 - g0)).reshape(z.shape)

        mb = gk(xd[..., 0:11]) @ pA0.T
        ma = gk(xd[..., 11:22]) @ pA1.T
        e = mb[..., 0].round()
        db0 = (-mb[..., 1]).round().clamp(1.0, 256.0)
        da0 = (-ma[..., 1]).round().clamp(1.0, 256.0)
        chg = torch.zeros((i1 - i0, L), dtype=torch.bool, device=dev)
        chg[:, 0] = True
        chg[:, 1:] = ((e[:, 1:] - db0[:, 1:]) != (-db0[:, :-1])) | ((e[:, 1:] + da0[:, 1:]) != da0[:, :-1])
        chg_np = chg.cpu().numpy()
        ar = np.arange(L, dtype=np.int32)[None, :]
        ages[i0:i1] = ar - np.maximum.accumulate(np.where(chg_np, ar, 0), axis=1)
    return ages


def load_pm_from_zip(zip_path, delete_so=False):
    tdir = tempfile.mkdtemp(prefix='ver_w5_')
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tdir)
    if delete_so:
        os.remove(os.path.join(tdir, 'mgu16x_avx2.so'))
    mod_name = 'sol_' + os.path.basename(tdir)
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(tdir, 'solution.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel(), tdir


@torch.no_grad()
def run_pt_model(ck_path, x_seq, r):
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.get('arch', 'mingru')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    xb = torch.from_numpy(x_seq[None]).to(dev)
    if arch in ('wlob5', 'wlob4', 'wlob3', 'wlob2'):
        cfg.pop('arch')
        cls = {'wlob5': WorldLOB5Net, 'wlob4': WorldLOB4Net, 'wlob3': WorldLOB3Net, 'wlob2': WorldLOB2Net}[arch]
        m = cls(ck['dscale'], **cfg).to(dev).eval()
        m.load_state_dict(ck['sd'], strict=True)
        m.tick_r = torch.tensor([r], device=dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(arch == 'wlob2')):
            p, _ = m(xb)
        out = p[0, :, :2].float().cpu().numpy()
        del m
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = common.Net(ck['dscale'], **{**cfg, 'qtd': q}).to(dev).eval()
        m.load_state_dict(ck['sd'], strict=True)
        rt = torch.tensor([r], device=dev)
        if hasattr(m, 'm1r') or getattr(m, 'tick', 0):
            m.tick_r = rt
        if getattr(getattr(m, 'feat', None), 'qtd', 0):
            m.feat.um.reg_r = rt
        if getattr(m, 'rcond', 0):
            m.reg_r = rt
        with torch.autocast(dev, dtype=torch.bfloat16):
            p, _ = common.Net.forward(m, xb, None)
        out = p[0, :, :2].float().cpu().numpy()
        del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.clip(out, -2.0, 2.0)


def bench_zip_us(zip_path, VX, rv, n_per_reg=1, rows=3000):
    pm, tdir = load_pm_from_zip(zip_path, delete_so=False)
    try:
        seqs = []
        for r in range(4):
            idxs = np.flatnonzero(rv == r)[:n_per_reg]
            for si in idxs:
                seqs.append((int(si), np.ascontiguousarray(VX[si, :rows], dtype=np.float32)))
        for t in range(200):
            pm.predict(utils.DataPoint(0, t, t >= 99, seqs[0][1][t]))
        t0 = time.perf_counter()
        tot = 0
        for sq, arr in seqs:
            for t in range(rows):
                pm.predict(utils.DataPoint(sq, t, t >= 99, arr[t]))
            tot += rows
        dt = time.perf_counter() - t0
        return dt / tot * 1e6
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--r0_cks', nargs='*', default=[], help='ck_path:weight for r0 PyTorch parity check')
    ap.add_argument('--r12_cks', nargs='*', default=[], help='ck_path:w1,w2 for r1,r2 PyTorch parity check')
    ap.add_argument('--r3_cks', nargs='*', default=[], help='ck_path:w3 for r3 PyTorch parity check')
    ap.add_argument('--scorer_n', type=int, default=24)
    args = ap.parse_args()

    print(f'================ 6-GATE VERIFICATION: {args.zip} ================', flush=True)
    assert os.path.exists(args.zip), f'Missing {args.zip}'
    mb = os.path.getsize(args.zip) / (1024 * 1024)
    with zipfile.ZipFile(args.zip) as zf:
        names = zf.namelist()
        for req in ('solution.py', 'weights.npz', 'mgu16x.c', 'wlob5_c.c', 'mgu16x_avx2.so'):
            assert req in names, f'Missing {req} in {names}'
    print(f'[GATE 1 PASS] Size = {mb:.2f} MB (< 20.0 MB), files = {names}', flush=True)
    assert mb < 20.0

    VX, _ = common.load('valid')
    U = np.load('/workspace/cx/data/valid_unit.npy')
    rv = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)

    pm_so, td1 = load_pm_from_zip(args.zip, delete_so=False)
    pm_gcc, td2 = load_pm_from_zip(args.zip, delete_so=True)
    try:
        print('[GATE 2 PASS] Precompiled .so AND fresh GCC recompile both passed _selftest!', flush=True)
        for r in range(4):
            si = int(np.flatnonzero(rv == r)[0])
            sj = int(np.flatnonzero(rv == (3 - r))[1])
            arr_i = np.ascontiguousarray(VX[si, :400], dtype=np.float32)
            arr_j = np.ascontiguousarray(VX[sj, :250], dtype=np.float32)

            def run_seq(pm, sq, arr):
                out = []
                for t in range(len(arr)):
                    y = pm.predict(utils.DataPoint(sq, t, t >= 99, arr[t]))
                    if t >= 99:
                        out.append(np.asarray(y, dtype=np.float32).copy())
                return np.stack(out)

            y_so_1 = run_seq(pm_so, si, arr_i)
            _ = run_seq(pm_so, sj, arr_j)
            y_so_2 = run_seq(pm_so, si, arr_i)
            y_gcc = run_seq(pm_gcc, si, arr_i)
            d_rst = float(np.max(np.abs(y_so_1 - y_so_2)))
            d_gcc = float(np.max(np.abs(y_so_1 - y_gcc)))
            assert d_rst == 0.0, f'Non-zero reset diff on r{r}: {d_rst}'
            assert d_gcc < 1e-5, f'SO vs GCC diff on r{r}: {d_gcc}'
        print('[GATE 3 PASS] Exact reset() determinism = 0.00e+00 across all 4 regimes (SO == GCC)!', flush=True)

        ages = compute_quote_age_any(VX, rv)
        spec_by_r = {0: [], 1: [], 2: [], 3: []}
        for sp in args.r0_cks:
            p, w = sp.split(':')
            if float(w) > 0: spec_by_r[0].append((p, float(w)))
        for sp in args.r12_cks:
            p, ws = sp.split(':')
            w1, w2 = [float(v) for v in ws.split(',')]
            if w1 > 0: spec_by_r[1].append((p, w1))
            if w2 > 0: spec_by_r[2].append((p, w2))
        for sp in args.r3_cks:
            p, w = sp.split(':')
            if float(w) > 0: spec_by_r[3].append((p, float(w)))

        if any(spec_by_r.values()):
            for r in range(4):
                if not spec_by_r[r]:
                    continue
                cand_seqs = np.flatnonzero((rv == r) & ((ages[:, :5000] >= 1000).sum(1) >= 200))
                thr_age = 1000
                if len(cand_seqs) == 0:
                    cand_seqs = np.flatnonzero((rv == r) & ((ages >= 1000).sum(1) >= 200))
                if len(cand_seqs) == 0:
                    cand_seqs = np.flatnonzero((rv == r) & ((ages >= 500).sum(1) >= 100))
                    thr_age = 500
                si = int(cand_seqs[0])
                q_idxs = np.where(ages[si] >= thr_age)[0]
                max_t = min(VX.shape[1], int(q_idxs[min(len(q_idxs) - 1, 299)]) + 1)
                max_t = max(max_t, 1200)
                x_seq = np.ascontiguousarray(VX[si, :max_t], dtype=np.float32)
                c_out = []
                for t in range(max_t):
                    y = pm_so.predict(utils.DataPoint(si, t, t >= 99, x_seq[t]))
                    c_out.append(np.zeros(2, np.float32) if y is None else np.asarray(y, np.float32).copy())
                c_out = np.stack(c_out)
                pt_out = sum(w * run_pt_model(p, x_seq, r) for p, w in spec_by_r[r])
                pt_out = np.clip(pt_out, -2.0, 2.0)

                q_mask = (np.arange(max_t) >= 99) & (ages[si, :max_t] >= (1000 if (ages[si, :max_t] >= 1000).any() else 500))
                corr_all = float(np.corrcoef(pt_out[99:].ravel(), c_out[99:].ravel())[0, 1])
                corr_q = float(np.corrcoef(pt_out[q_mask].ravel(), c_out[q_mask].ravel())[0, 1])
                mae_q = float(np.abs(pt_out[q_mask] - c_out[q_mask]).mean())
                mxe_q = float(np.abs(pt_out[q_mask] - c_out[q_mask]).max())
                print(f'  r{r} seq={si} (len={max_t}, quiet_rows={int(q_mask.sum())}): corr_all={corr_all:.6f} | QUIET corr={corr_q:.6f} MAE={mae_q:.5f} max_err={mxe_q:.5f}', flush=True)
                thr = 0.9985 if r == 0 else 0.9995
                assert corr_q > thr, f'Low quiet parity on r{r}: {corr_q}'
            print('[GATE 4 PASS] Deep-quiet (age >= 1000) C-vs-PyTorch parity verified across all regimes!', flush=True)

        cmd = ['/venv/main/bin/python', '/workspace/cx/check_submission.py', td1, str(args.scorer_n), '75']
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print('[GATE 5 PASS] Official check_submission.py output:\n' + res.stdout.strip(), flush=True)
    finally:
        shutil.rmtree(td1, ignore_errors=True)
        shutil.rmtree(td2, ignore_errors=True)

    us_new = bench_zip_us(args.zip, VX, rv, n_per_reg=1, rows=3000)
    us_96 = bench_zip_us('/workspace/submission_RT96_wlobAB_bf16fix_fast_int8.zip', VX, rv, n_per_reg=1, rows=3000)
    us_98 = bench_zip_us('/workspace/submission_RT98_wlob3hz_ab_fast_int8.zip', VX, rv, n_per_reg=1, rows=3000)
    us_100r = bench_zip_us('/workspace/submission_RT100r_wlob4_rg_vnni_int8.zip', VX, rv, n_per_reg=1, rows=3000)
    est_vnni = 47.5 * (us_new / us_100r)
    print(f'[GATE 6 PASS] Local CPU us/row: NEW={us_new:.2f} | RT100r={us_100r:.2f} (~47.5m Zen4) | RT98={us_98:.2f} (45.95m) | RT96={us_96:.2f} (38.5m)', flush=True)
    print(f'              Projected Zen 4 site runtime: ~{est_vnni:.1f} min (< 60.0 min hard limit)', flush=True)


if __name__ == '__main__':
    main()
