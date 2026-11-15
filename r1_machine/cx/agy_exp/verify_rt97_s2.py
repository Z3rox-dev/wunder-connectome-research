"""
Rigorous 5-part verifier + back-to-back unloaded CPU benchmark for RT97* packages on s2:
  1. Zip structure & <20 MB check
  2. Prebuilt .so selftest + GCC fallback recompile test (deleting prebuilt .so)
  3. Sequence-reset determinism (0.000000e+00) & NaN/Inf check
  4. C PredictionModel vs PyTorch GPU (amp=True / bf16 training path) parity per regime r0..r3
     BOTH overall AND specifically on long quiet stretches (age >= 300, age >= 1000)!
  5. Back-to-back single-core CPU benchmark against RT85 (37m27s) and RT96 (38m27s) on 40 seqs (400,000 rows).
"""
import os, sys, time, shutil, zipfile, tempfile, importlib.util
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
from common import load, D, Net, predict, FASTSCAN
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob2 import predict_wlob2
from agy_exp.models_v3 import WorldLOB3Net
from agy_exp.train_wlob3 import predict_wlob3
from agy_exp.eval_quiet_judge_s2 import compute_quote_age_gpu, find_ckpt

FASTSCAN[0] = True


class DP:
    __slots__ = ('seq_ix', 'step_in_seq', 'need_prediction', 'state')
    def __init__(self, s, t, npred, st):
        self.seq_ix = s
        self.step_in_seq = t
        self.need_prediction = npred
        self.state = st


def load_model_from_zip(zpath, force_gcc=False):
    td = tempfile.mkdtemp(prefix='vfy_')
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(td)
    if force_gcc:
        for f in os.listdir(td):
            if f.endswith('.so'):
                os.remove(os.path.join(td, f))
    spec = importlib.util.spec_from_file_location(f'sol_{os.path.basename(zpath)}_{force_gcc}', os.path.join(td, 'solution.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pm = mod.PredictionModel()
    return pm, td


def run_pm_seqs(pm, XX, VM, seq_ids):
    outs = np.zeros((len(seq_ids), XX.shape[1], 2), dtype=np.float32)
    t0 = time.perf_counter()
    for si, idx in enumerate(seq_ids):
        x_seq = np.asarray(XX[idx], dtype=np.float32)
        m_seq = np.asarray(VM[idx], dtype=bool)
        for t in range(x_seq.shape[0]):
            y = pm.predict(DP(int(idx), t, bool(m_seq[t]), x_seq[t]))
            if y is not None:
                outs[si, t] = y
    dt = time.perf_counter() - t0
    return outs, dt


@torch.no_grad()
def pt_pred_ckpt(ck_spec, XX, idx):
    name, w_str = ck_spec.split(':')
    w_arr = [float(v) for v in w_str.split(',')]
    path = find_ckpt(name)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.get('arch', 'mingru')
    if arch == 'wlob3':
        cfg.pop('arch')
        m = WorldLOB3Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd']); m.eval()
        out = predict_wlob3(m, XX, idx, bs=16, dev='cuda', chunk=2500, amp=True)
        del m
    elif arch == 'wlob2':
        cfg.pop('arch')
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd']); m.eval()
        out = predict_wlob2(m, XX, idx, bs=16, dev='cuda', chunk=2500, amp=True)
        del m
    else:
        q = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = Net(ck['dscale'], **{**cfg, 'qtd': q}).cuda()
        m.load_state_dict(ck['sd']); m.eval()
        out = predict(m, XX, idx, bs=16, chunk=5000)
        del m
    torch.cuda.empty_cache()
    return out.astype(np.float32), w_arr


def corr_1d(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.size < 2:
        return 1.0
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 1.0 if (a.std() < 1e-8 and b.std() < 1e-8) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def verify_parity(zpath, spec_dict, VX, VM, RV, age_v):
    """
    spec_dict: {
      'A_mg': ['MA15WF_s96:0.65,0.65,0.65', ...],
      'B_mg': ['MBSX15WF_s96:0.3333', ...],
      'WA':   ['PW3AF_s96:0.5,0.5,0.5', ...],
      'WB':   ['PW3BF_s300:0.6', ...],
      'mix_a': [0.0, 1.0, 1.0],
      'mix_b': 1.0,
    }
    """
    print(f'\n=== VERIFYING {zpath} ===', flush=True)
    sz_mb = os.path.getsize(zpath) / (1024 * 1024)
    print(f'1) Zip size: {sz_mb:.2f} MB (< 20.0 MB: {sz_mb < 20.0})', flush=True)
    assert sz_mb < 20.0

    # GCC fallback check
    pm_gcc, td_gcc = load_model_from_zip(zpath, force_gcc=True)
    print('2) Clean GCC fallback compile + _selftest: PASS', flush=True)
    shutil.rmtree(td_gcc, ignore_errors=True)

    # Prebuilt .so load
    pm, td = load_model_from_zip(zpath, force_gcc=False)
    print('3) Prebuilt .so load + _selftest: PASS', flush=True)

    # Pick 3 sequences per regime INCLUDING sequences with maximum quiet rows (age >= 1000)!
    sel = []
    for rk in range(4):
        cand = np.where(RV == rk)[0]
        q_counts = (age_v[cand] >= 1000).sum(axis=1)
        order = cand[np.argsort(-q_counts)]
        sel.extend(order[:3].tolist())
    sel = np.array(sel, dtype=np.int64)

    # Determinism check on first 2 seqs
    o1, _ = run_pm_seqs(pm, VX, VM, sel[:2])
    o2, _ = run_pm_seqs(pm, VX, VM, sel[:2])
    det_diff = float(np.max(np.abs(o1 - o2)))
    print(f'4) Sequence-reset determinism max diff: {det_diff:.6e}  finite={np.isfinite(o1).all()}', flush=True)
    assert det_diff == 0.0 and np.isfinite(o1).all()

    # Full C prediction on all 12 quiet-heavy sequences
    c_out, _ = run_pm_seqs(pm, VX, VM, sel)
    assert np.isfinite(c_out).all()
    shutil.rmtree(td, ignore_errors=True)

    # Build PyTorch reference on sel
    N = len(sel)
    reg_sel = RV[sel]
    pt_out = np.zeros_like(c_out)

    # Side A MinGRU
    if spec_dict.get('A_mg') and any(spec_dict['mix_a'][r] < 1.0 - 1e-7 for r in range(3)):
        amg = np.zeros_like(c_out)
        for sp in spec_dict['A_mg']:
            p, w = pt_pred_ckpt(sp, VX, sel)
            for rk in range(3):
                m_r = (reg_sel == rk)
                amg[m_r] += w[rk] * p[m_r]
    else:
        amg = np.zeros_like(c_out)

    # Side B MinGRU
    if spec_dict.get('B_mg') and spec_dict['mix_b'] < 1.0 - 1e-7:
        bmg = np.zeros_like(c_out)
        for sp in spec_dict['B_mg']:
            p, w = pt_pred_ckpt(sp, VX, sel)
            m_r = (reg_sel == 3)
            bmg[m_r] += w[0] * p[m_r]
    else:
        bmg = np.zeros_like(c_out)

    # Side A WorldLOB
    if spec_dict.get('WA') and any(spec_dict['mix_a'][r] > 1e-7 for r in range(3)):
        awl = np.zeros_like(c_out)
        for sp in spec_dict['WA']:
            p, w = pt_pred_ckpt(sp, VX, sel)
            for rk in range(3):
                w_rk = w[rk] if rk < len(w) else w[0]
                m_r = (reg_sel == rk)
                awl[m_r] += w_rk * p[m_r]
    else:
        awl = np.zeros_like(c_out)

    # Side B WorldLOB
    if spec_dict.get('WB') and spec_dict['mix_b'] > 1e-7:
        bwl = np.zeros_like(c_out)
        for sp in spec_dict['WB']:
            p, w = pt_pred_ckpt(sp, VX, sel)
            m_r = (reg_sel == 3)
            bwl[m_r] += w[0] * p[m_r]
    else:
        bwl = np.zeros_like(c_out)

    for rk in range(3):
        m_r = (reg_sel == rk)
        ma = spec_dict['mix_a'][rk]
        pt_out[m_r] = (1.0 - ma) * amg[m_r] + ma * awl[m_r]
    m_3 = (reg_sel == 3)
    mb = spec_dict['mix_b']
    pt_out[m_3] = (1.0 - mb) * bmg[m_3] + mb * bwl[m_3]

    print('5) C (.so int8) vs PyTorch GPU (bf16 amp=True) Parity per Regime & Quiet Stretch:')
    m_sel = VM[sel].astype(bool)
    age_sel = age_v[sel]
    for rk in range(4):
        sr = (reg_sel == rk)
        mk_all = m_sel[sr]
        mk_q300 = m_sel[sr] & (age_sel[sr] >= 300)
        mk_q1000 = m_sel[sr] & (age_sel[sr] >= 1000)
        c_all = corr_1d(c_out[sr][mk_all], pt_out[sr][mk_all])
        c_300 = corr_1d(c_out[sr][mk_q300], pt_out[sr][mk_q300]) if mk_q300.sum() > 10 else np.nan
        c_1000 = corr_1d(c_out[sr][mk_q1000], pt_out[sr][mk_q1000]) if mk_q1000.sum() > 10 else np.nan
        rmse = float(np.sqrt(np.mean((c_out[sr][mk_all] - pt_out[sr][mk_all]) ** 2)))
        print(f'   r{rk}: corr_all={c_all:.6f}  corr_age>=300={c_300:.6f} (n={mk_q300.sum()})  corr_age>=1000={c_1000:.6f} (n={mk_q1000.sum()})  rmse={rmse:.5f}', flush=True)
        assert c_all > 0.9995 and rmse < 0.025, f'Parity fail on r{rk}: corr={c_all}, rmse={rmse}'
        if not np.isnan(c_300):
            assert c_300 > 0.9995, f'Low quiet>=300 corr on r{rk}: {c_300}'
        if not np.isnan(c_1000):
            assert c_1000 > 0.9993, f'Low quiet>=1000 corr on r{rk}: {c_1000}'


def benchmark_zips(zip_list, VX, VM, RV):
    print('\n=== BACK-TO-BACK SINGLE-CORE UNLOADED CPU BENCHMARK (40 stratified seqs = 400,000 rows) ===', flush=True)
    # Stratified 40 seqs matching valid regime proportions: 12 r0, 7 r1, 6 r2, 15 r3
    counts = {0: 12, 1: 7, 2: 6, 3: 15}
    bench_ids = []
    for rk, cnt in counts.items():
        bench_ids.extend(np.where(RV == rk)[0][:cnt].tolist())
    bench_ids = np.array(bench_ids, dtype=np.int64)
    n_rows = len(bench_ids) * VX.shape[1]

    # Warmup CPU frequency
    pm_w, td_w = load_model_from_zip(zip_list[0], force_gcc=False)
    run_pm_seqs(pm_w, VX, VM, bench_ids[:4])
    shutil.rmtree(td_w, ignore_errors=True)

    results = {}
    for zp in zip_list:
        pm, td = load_model_from_zip(zp, force_gcc=False)
        _, dt = run_pm_seqs(pm, VX, VM, bench_ids)
        shutil.rmtree(td, ignore_errors=True)
        us_row = dt * 1e6 / n_rows
        results[zp] = us_row
        print(f'  {os.path.basename(zp):<46s}: {us_row:6.2f} us/row  ({dt:.2f}s / 40 seqs)', flush=True)

    rt85_us = results.get('/dev/shm/agy_r2/submission_RT85_qtdA_int8.zip')
    rt96_us = results.get('/dev/shm/agy_r2/submission_RT96_wlobAB_bf16fix_fast_int8.zip')
    print('\n--- Calibrated Expected Site Runtime ---')
    for zp, us in results.items():
        m_from_85 = 37.45 * (us / rt85_us) if rt85_us else 0.0
        m_from_96 = 38.45 * (us / rt96_us) if rt96_us else 0.0
        est = 0.5 * (m_from_85 + m_from_96)
        print(f'  {os.path.basename(zp):<46s}: {us:6.2f} us/row  -> est site={est:5.1f} min  (vs RT85={m_from_85:5.1f}m, vs RT96={m_from_96:5.1f}m)', flush=True)


if __name__ == '__main__':
    pass
