import importlib.util
import os
import sys
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

sys.path.insert(0, "/workspace/cx")
os.chdir("/workspace/cx")
from common import load, splits, D

UNITS = np.array([0.125, 0.241, 0.469, 0.657], dtype=np.float32)


class DataPoint:
    __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")

    def __init__(self, a, b, c, d):
        self.seq_ix = a
        self.step_in_seq = b
        self.need_prediction = c
        self.state = d


def load_pm(pkg_dir, mod_name):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(pkg_dir, "solution.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel()


def run_seq(m, seq_ix, x, N=3500):
    out = []
    for t in range(N):
        y = m.predict(DataPoint(seq_ix, t, t >= 99, x[t]))
        if y is not None:
            out.append(y.copy())
    return np.asarray(out, dtype=np.float32)


def main():
    ref_dir = sys.argv[1]
    cand_dir = sys.argv[2]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 3500

    TX, _ = load("train")
    VX, _ = load("valid")
    sp = splits()
    v2 = np.sort(sp["v2"])
    hold = np.sort(sp["hold"])
    vu = np.load(D + "valid_unit.npy")
    tu = np.load(D + "train_unit.npy")
    rv = np.argmin(np.abs(vu[:, None] - UNITS[None]), 1)
    rt = np.argmin(np.abs(tu[:, None] - UNITS[None]), 1)

    seqs = []
    for r in range(4):
        idx = v2[rv[v2] == r][:2]
        for j, i in enumerate(idx):
            seqs.append((f"v2_r{r}_{j}", VX[i]))
    hr3 = hold[rt[hold] == 3][:2]
    for j, i in enumerate(hr3):
        seqs.append((f"hold_r3_{j}", TX[i]))

    m_ref = load_pm(ref_dir, "sol_ref")
    m_v6 = load_pm(cand_dir, "sol_v6")
    m_v6._pr_log = []

    max_all = 0.0
    max_012 = 0.0
    for s_id, (label, x) in enumerate(seqs):
        p_ref = run_seq(m_ref, s_id, x, N=N)
        p_v6 = run_seq(m_v6, s_id, x, N=N)
        assert np.isfinite(p_v6).all(), f"Non-finite output in {label}"
        diff = float(np.abs(p_ref - p_v6).max())
        mdiff = float(np.abs(p_ref - p_v6).mean())
        max_all = max(max_all, diff)
        if "_r3_" not in label:
            max_012 = max(max_012, diff)
        print(f"{label:12s} N={N} max_diff={diff:.6e} mean_diff={mdiff:.6e}", flush=True)

    ro_vals = sorted(set(round(x[3], 4) for x in m_v6._pr_log))
    n_vals = sorted(set(x[1] for x in m_v6._pr_log))
    print(f"_pr_log count={len(m_v6._pr_log)} n_vals={n_vals} ro_vals={ro_vals}", flush=True)
    for row in m_v6._pr_log[:12]:
        print("  log:", row, flush=True)

    assert max_012 < 2.5e-2, f"r0/r1/r2 K2_PACK parity too large: {max_012}"
    assert max_all < 2.5e-2, f"Overall max_diff too large: {max_all}"
    assert 1.0 in ro_vals and 0.4 in ro_vals, f"Expected both 1.0 and 0.4 in _pr_log, got {ro_vals}"
    assert n_vals == [99, 400, 1000, 3000], f"Unexpected pr_n triggers: {n_vals}"
    print(f"PARITY_LONG_OK max_012={max_012:.2e} max_all={max_all:.6e}", flush=True)


if __name__ == "__main__":
    main()
