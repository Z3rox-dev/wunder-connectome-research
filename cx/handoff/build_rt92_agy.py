"""RT88_agy (2026-11-11): Universal submission builder on mgu16x_q11_agy.c.
Supports:
  1. Optional 3-engine zero-overhead regime routing (--A0 for reg==0 unmirrored specialists, --A for reg in (1,2) mirrored specialists, B for reg==3) — eliminates Side-A student mirror bleed on r0 at zero wall-clock cost!
  2. Exact volume decode CX_QTD=1 (qtd.pt) and CX_QTD=501 (qtd_v4_sym.pt), per-model qtd tables, on A0, A, and B.
  3. 32-bin z-lattice distributional head (--tick 8 / --tick 9, nb=32: exact analytical yk = clip(unit_r * (z_grid - sp), -2, 2) readout, rows == 64 fp16 head).
  4. Exact 12-spread qpx_v2 C decoding (mg_spread: 100.000% parity with PyTorch double ndtr across r0..r3) + empirical-Bayes m10s tables from m10s_qpx_fit.npz for nb=15 (and optionally --sp25 for nb=25).
Usage:
  python build_rt88_agy.py OUTDIR [--A0 CK:w0 ...] --A CK:w0,w1,w2 [CK:w0,w1,w2 ...] [--Bswap IDX:CK ...] [--sp15 1] [--sp25 0]
"""
import sys, os, io, zipfile, subprocess, importlib.util, tempfile, ctypes as C, numpy as np, torch
sys.path.insert(0, "/workspace/cx")
import make_csub6_tkspr as M
from cmg.pack import pack16x

HERE = os.path.dirname(os.path.abspath(__file__))
a = sys.argv[1:]
out = a[0]
os.makedirs(out, exist_ok=True)
sp15 = int(a[a.index("--sp15") + 1]) if "--sp15" in a else 1
sp15a = int(a[a.index("--sp15a") + 1]) if "--sp15a" in a else sp15
sp15b = int(a[a.index("--sp15b") + 1]) if "--sp15b" in a else sp15
sp25 = int(a[a.index("--sp25") + 1]) if "--sp25" in a else 0

zf = zipfile.ZipFile("/workspace/submission_RT70a_spr_regw.zip")
z = dict(np.load(io.BytesIO(zf.read("weights.npz"))))
sol_src = zf.read("solution.py").decode()

def rep(old, new):
    global sol_src
    assert sol_src.count(old) == 1, f"patch miss: {old[:80]!r}"
    sol_src = sol_src.replace(old, new)

# 1. C library init, mg_spread signature, _selftest for optional a0, and mg_q8_reset
rep("    try:\n        for tag in (\"a\", \"b\"):",
    "    try:\n        for tag in ((\"a0\", \"a\", \"b\") if \"a0_dims\" in z else (\"a\", \"b\")):")
rep("l = C.CDLL(str(so)); l.mg_step.restype = None\n                if _selftest(l, z):\n                    lib = l; break",
    "l = C.CDLL(str(so)); l.mg_step.restype = None; l.mg_spread.restype = C.c_int\n                if _selftest(l, z):\n                    lib = l; break\n                if hasattr(l, \"mg_q8_reset\"): l.mg_q8_reset()")
old2 = "l = C.CDLL(str(so)); l.mg_step.restype = None\n            if not _selftest(l, z):\n                raise RuntimeError(\"C kernel self-test failed\")\n            lib = l"
rep(old2,
    "l = C.CDLL(str(so)); l.mg_step.restype = None; l.mg_spread.restype = C.c_int\n            if not _selftest(l, z):\n                raise RuntimeError(\"C kernel self-test failed\")\n            lib = l\n        if hasattr(lib, \"mg_q8_reset\"): lib.mg_q8_reset()")

# 2. Per-model exact volume decode tables + exact qpx_v2 spread tables in _Eng
old3 = "        self.sw = np.ascontiguousarray(z[\"sw\"], np.float32) if \"sw\" in z else None\n"
rep(old3, old3 +
    "        self.qtd = [(int(i), 112 + int(dims[int(i)][9]), np.ascontiguousarray(z[\"%s_qcs_%d\" % (tag, int(i))], np.float32), np.ascontiguousarray(z[\"%s_qms_%d\" % (tag, int(i))], np.float32)) for i in z[tag + \"_qtd\"]] if (tag + \"_qtd\") in z else []\n"
    "        self.pq = [np.ascontiguousarray(z[\"qpx_q\"][r], np.float64) for r in range(4)] if \"qpx_q\" in z else None\n"
    "        self.pqp = [q.ctypes.data_as(C.POINTER(C.c_double)) for q in self.pq] if self.pq is not None else None\n"
    "        self.pa = np.ascontiguousarray(z[\"qpx_a1\"], np.float64) if \"qpx_a1\" in z else None\n"
    "        self.pap = self.pa.ctypes.data_as(C.POINTER(C.c_double)) if self.pa is not None else None\n"
    "        self.f_sp = getattr(lib, \"mg_spread\", None)\n")

old4 = "        self.reg = r; self.last_st = -1\n"
rep(old4, old4 +
    "        for i, o, qcs, qms in self.qtd:\n"
    "            w = self.Wf[i]\n"
    "            for b in range(4):\n"
    "                p = o + b * 357 + 4; w[p:p + 199] = qcs[r]; w[p + 320:p + 353] = qms[r, b]\n")

# Initialize set_reg in _Eng.__init__ so Side B (reg=3) and A0/A load qtd & m10s immediately
rep("        self.f = lib.mg_step; self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op); self.reset()\n",
    "        self.f = lib.mg_step; self.args = (self.nm, self.hp, self.Wfp, self.Whp, self.Sp, self.xp, self.op); self.set_reg(self.reg); self.reset()\n")

# Upgrade _Eng.step to use exact C mg_spread across all 4 regimes (r0..r3) when m10s is present
old_step = """        if self.m10s and self.sw is not None and (self.reg == 0 or self.reg == 2):
            w = self.sw[self.reg]
            st = int(np.rint(np.dot(self.xb[:22], w[:22]) + w[22])) - 1
            if st < 0: st = 0
            elif st > 3: st = 3
            if st != self.last_st:
                self.last_st = st
                r = self.reg
                for i, ms in self.m10s:
                    self.Wf[i][-ms.shape[2]:] = ms[r, st]"""
new_step = """        if self.m10s:
            if self.m10s[0][1].shape[1] == 12 and self.pqp is not None and self.f_sp is not None:
                st = self.f_sp(self.xp, self.pqp[self.reg], self.pap)
                if st != self.last_st:
                    self.last_st = st; r = self.reg
                    for i, ms in self.m10s:
                        self.Wf[i][-ms.shape[2]:] = ms[r, st]
            elif self.sw is not None and (self.reg == 0 or self.reg == 2):
                w = self.sw[self.reg]
                st = int(np.rint(np.dot(self.xb[:22], w[:22]) + w[22])) - 1
                st = 0 if st < 0 else (3 if st > 3 else st)
                if st != self.last_st:
                    self.last_st = st; r = self.reg
                    for i, ms in self.m10s:
                        self.Wf[i][-ms.shape[2]:] = ms[r, st]"""
rep(old_step, new_step)

# 3. 2-engine or 3-engine (A0 / A / B) buffered warm-up routing
rep("        self.A = _Eng(lib, z, \"a\"); self.B = _Eng(lib, z, \"b\")\n",
    "        self.A0 = _Eng(lib, z, \"a0\") if \"a0_dims\" in z else None; self.A = _Eng(lib, z, \"a\"); self.B = _Eng(lib, z, \"b\")\n")
rep("        self.A.reset(); self.B.reset(); self.route = None; self.n = 0; self.prev = None\n",
    "        if self.A0 is not None: self.A0.reset()\n        self.A.reset(); self.B.reset(); self.eng = None; self.n = 0; self.prev = None; self.buf = []\n")
rep("        if reg != 3:\n            self.A.set_reg(reg)\n        return reg == 3\n",
    "        if reg == 3:\n            self.B.set_reg(3); return self.B\n        if reg == 0 and self.A0 is not None:\n            self.A0.set_reg(0); return self.A0\n        self.A.set_reg(reg); return self.A\n")
old_pred = """        if self.route is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            if self.n >= WARM or data_point.need_prediction:
                self.route = self._decide()
            ya = self.A.step(x); yb = self.B.step(x)
            if not data_point.need_prediction:
                return None
            return (yb if self.route else ya).copy()
        y = (self.B if self.route else self.A).step(x)
        return y.copy() if data_point.need_prediction else None"""
new_pred = """        if self.eng is None:
            xs = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            self.s1 += xs; self.s2 += xs * xs
            if self.prev is not None:
                dd = np.abs(xs - self.prev); self.sad += dd; self.sch += (dd > 1e-6)
            self.prev = xs; self.n += 1
            if self.n >= WARM or data_point.need_prediction:
                self.eng = self._decide()
            self.buf.append(np.array(x, dtype=np.float32))
            if self.eng is None:
                return None
            for xb in self.buf:
                y = self.eng.step(xb)
            self.buf = []
            return y.copy() if data_point.need_prediction else None
        y = self.eng.step(x)
        return y.copy() if data_point.need_prediction else None"""
rep(old_pred, new_pred)

open(os.path.join(out, "solution.py"), "w").write(sol_src)
src = open(os.path.join(HERE, "mgu16x_q11_agy.c")).read()
open(os.path.join(out, "mgu16x.c"), "w").write(src)
subprocess.run(["gcc", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffast-math", "-shared", "-fPIC", "-o", os.path.join(out, "mgu16x_avx2.so"), os.path.join(out, "mgu16x.c"), "-lm"], check=True)

# Store exact qpx_v2 spread knots & weights in weights.npz (~3.4 KB)
dq = torch.load("/workspace/cx/runs/qpx_v2.pt", weights_only=False, map_location="cpu")
z["qpx_q"] = dq["q"].double().numpy()
z["qpx_a1"] = np.concatenate([(dq["A0"][1] / dq["nw"]).double().numpy(), (dq["A1"][1] / dq["nw"]).double().numpy()])

QTCACHE = {}
def qtables(qtd_mode):
    volv = int(qtd_mode) // 100
    f = {0: "/workspace/cx/runs/qtd.pt", 5: "/workspace/cx/runs/qtd_v4_sym.pt"}[volv]
    if f not in QTCACHE:
        q = torch.load(f, weights_only=False, map_location="cpu")
        sl = torch.exp(q["L"].double())
        cum = torch.cat([torch.zeros(4, 1, dtype=torch.float64), torch.cumsum(sl, 1)], 1)
        A = q["A"].double()
        sc = torch.maximum(q["iqr"], 2 * q["dsc"]).double()
        dsc = q["dsc"].double()
        off = torch.as_tensor(q["off"]).double() if "off" in q else torch.zeros(4, 4, 11, dtype=torch.float64)
        cumc = cum - cum[:, 49:50]
        medc = (q["med"].double() - off) - cum[:, 49][:, None, None] * A.sum(1)[None]
        QTCACHE[f] = dict(sl=sl, cumc=cumc, A=A, medc=medc, sc=sc, dsc=dsc,
                          cs=torch.cat([cumc, sl], 1).float().numpy(),
                          ms=torch.cat([medc, sc, dsc], 2).float().numpy())
    return QTCACHE[f]

def qtd_mode_of(ck):
    q = int(ck["cfg"].get("qtd", 0))
    if q: return q
    if ck["cfg"].get("unmix") == 1 and "feat.um.W0" not in ck["sd"]: return 1
    return 0

FIT_M10S = None
def get_fit_m10s():
    global FIT_M10S
    if FIT_M10S is None:
        FIT_M10S = np.load("/workspace/cx/runs/m10s_qpx_fit.npz")
    return FIT_M10S

Z_UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float64)

def make_zhead_m10s(nb, scale_r):
    z_grid = np.array([-20.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0] + [float(k) for k in range(1, nb - 9)] + [28.0], dtype=np.float64)
    assert len(z_grid) == nb
    m10s = np.zeros((4, 12, 4 * nb), np.float32)
    for r in range(4):
        for st in range(12):
            sp = float(st + 1)
            yk = np.clip(Z_UNITS[r] * (z_grid - sp), -2.0, 2.0)
            m1 = np.tile((np.abs(yk) * yk * scale_r[r]).astype(np.float32), 2)
            m0 = np.tile(np.abs(yk).astype(np.float32), 2)
            m10s[r, st] = np.concatenate([m1, m0])
    return m10s

def pack_model(path, is_b, scale_r):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    qmode = qtd_mode_of(ck)
    assert qmode in (0, 1, 501), f"unsupported qtd mode {qmode} in {path}"
    tick = int(ck.get("cfg", {}).get("tick", 0))
    if qmode:
        t = qtables(qmode)
        sd = dict(ck["sd"])
        for i in range(4):
            sd.update({f"feat.um.cum{i}": t["cumc"][0], f"feat.um.sl{i}": t["sl"][0], f"feat.um.W{i}": t["A"][i],
                       f"feat.um.mu{i}": t["medc"][0, i], f"feat.um.sd{i}": t["sc"][0, i], f"feat.um.dsd{i}": t["dsc"][0, i]})
        ck2 = dict(ck); ck2["sd"] = sd; ck2["cfg"] = {k: v for k, v in ck["cfg"].items() if k != "qtd"}
    else:
        t = None; ck2 = dict(ck)

    if tick in (8, 9):
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
        torch.save(ck2, tmp)
        (Fp, Hp), dims = pack16x(tmp)
        os.remove(tmp)
        nb = int(dims[3])
        m10s = make_zhead_m10s(nb, scale_r)
        Fp = Fp.copy(); Fp[-4 * nb:] = m10s[3 if is_b else 0, 0]
        m10_r = None
    elif (nb_ck := int(ck["sd"]["m1"].shape[1])) == 15 and (sp15b if is_b else sp15a):
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
        torch.save(ck2, tmp)
        (Fp, Hp), dims = pack16x(tmp)
        os.remove(tmp)
        fm = get_fit_m10s()
        m10s = np.zeros((4, 12, 60), np.float32)
        for r in range(4):
            for st in range(12):
                m10s[r, st] = np.concatenate([(fm["m1_15"][r, st] * scale_r[r]).ravel(), fm["m0_15"][r, st].ravel()]).astype(np.float32)
        Fp = Fp.copy(); Fp[-60:] = m10s[3 if is_b else 0, 0]
        m10_r = None
    elif nb_ck == 25 and sp25 and tick == 1:
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
        torch.save(ck2, tmp)
        (Fp, Hp), dims = pack16x(tmp)
        os.remove(tmp)
        fm = get_fit_m10s()
        m10s = np.zeros((4, 12, 100), np.float32)
        for r in range(4):
            for st in range(12):
                m10s[r, st] = np.concatenate([(fm["m1_25"][r, st] * scale_r[r]).ravel(), fm["m0_25"][r, st].ravel()]).astype(np.float32)
        Fp = Fp.copy(); Fp[-100:] = m10s[3 if is_b else 0, 0]
        m10_r = None
    else:
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
        torch.save(ck2, tmp)
        (Fp, Hp), dims, m10_r, m10s, hwr, hbr = M.pack16x_tk(tmp, is_b, scale_r)
        os.remove(tmp)
        assert hwr is None and hbr is None

    if qmode:
        Fp = Fp.copy(); SX = int(dims[9])
        for b in range(4):
            p = 112 + SX + b * 357
            assert int(Fp[p]) == (22, 33, 74, 85)[b] and int(Fp[p + 1]) == 80, (Fp[p], Fp[p + 1])
            Fp[p + 1] = 0.0
    return (Fp, Hp), dims, m10_r, m10s, t

def write_tag(tag, specs):
    cks = [sp.split(":")[0] for sp in specs]
    raw_w = [[float(v) for v in sp.split(":")[1].split(",")] for sp in specs]
    Wl = [[w[0], w[0], w[0]] if len(w) == 1 else w for w in raw_w]
    n = len(cks)
    for q in range(3): assert abs(sum(w[q] for w in Wl) - 1.0) < 1e-6, (f"{tag} weights must sum to 1", q)
    P = [pack_model(cks[i], False, [n * Wl[i][0], n * Wl[i][1], n * Wl[i][2], 1.0]) for i in range(n)]
    for k in [k for k in z if k.startswith(tag + "_")]: z.pop(k)
    z[tag + "_dims"] = np.array([d for _, d, _, _, _ in P], np.int32)
    qi = []
    for i, ((Fp, Hp), _, m10_r, m10s, qt) in enumerate(P):
        z[f"{tag}_f{i}"] = Fp; z[f"{tag}_h{i}"] = Hp
        if m10_r is not None: z[f"{tag}_m10_{i}"] = m10_r
        if m10s is not None: z[f"{tag}_m10s_{i}"] = m10s
        if qt is not None:
            qi.append(i); z[f"{tag}_qcs_{i}"] = qt["cs"]; z[f"{tag}_qms_{i}"] = qt["ms"]
    if qi: z[tag + "_qtd"] = np.array(qi, np.int32)
    print(f"{tag.upper()} models:", cks, Wl, "qtd:", qi)

for k in [k for k in z if k.startswith("a0_")]: z.pop(k)
z.pop("ref_a0", None)
if "--A0" in a:
    i0 = a.index("--A0") + 1; specs0 = []
    while i0 < len(a) and not a[i0].startswith("--"): specs0.append(a[i0]); i0 += 1
    write_tag("a0", specs0)

if "--A" in a:
    i0 = a.index("--A") + 1; specs = []
    while i0 < len(a) and not a[i0].startswith("--"): specs.append(a[i0]); i0 += 1
    write_tag("a", specs)

if "--Bswap" in a:
    i0 = a.index("--Bswap") + 1
    b_nb = len(z["b_dims"])
    b_qi = set(z["b_qtd"].tolist()) if "b_qtd" in z else set()
    b_dims = [list(d) for d in z["b_dims"]]
    while i0 < len(a) and not a[i0].startswith("--"):
        parts = a[i0].split(":"); i0 += 1
        j = int(parts[0]); ck = parts[1]; w3 = float(parts[2]) * b_nb if len(parts) > 2 else 1.0
        (Fp, Hp), d, m10_r, m10s, qt = pack_model(ck, True, [1.0, 1.0, 1.0, w3])
        b_dims[j] = list(d)
        z[f"b_f{j}"] = Fp; z[f"b_h{j}"] = Hp
        for pfx in ("b_m10_", "b_m10s_", "b_qcs_", "b_qms_"): z.pop(f"{pfx}{j}", None)
        if m10_r is not None: z[f"b_m10_{j}"] = m10_r
        if m10s is not None: z[f"b_m10s_{j}"] = m10s
        if qt is not None:
            b_qi.add(j); z[f"b_qcs_{j}"] = qt["cs"]; z[f"b_qms_{j}"] = qt["ms"]
        else:
            b_qi.discard(j)
        print("B swap:", j, ck, "w3_scale:", w3, "dims:", d, "qtd:", qt is not None, "m10s:", m10s.shape if m10s is not None else None)
    z["b_dims"] = np.array(b_dims, np.int32)
    if b_qi: z["b_qtd"] = np.array(sorted(b_qi), np.int32)
    else: z.pop("b_qtd", None)

spec = importlib.util.spec_from_file_location("sol", os.path.join(out, "solution.py"))
sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
lib = C.CDLL(os.path.join(out, "mgu16x_avx2.so")); lib.mg_step.restype = None; lib.mg_spread.restype = C.c_int
tags = ("a0", "a", "b") if "a0_dims" in z else ("a", "b")
for tag in tags:
    e = sol._Eng(lib, z, tag)
    z["ref_" + tag] = np.stack([e.step(x).copy() for x in z["ref_x"]]).astype(np.float32)
    lib.mg_q8_reset()
np.savez(os.path.join(out, "weights.npz"), **z)
ok = sol._selftest(lib, dict(np.load(os.path.join(out, "weights.npz"))))
print("tags:", tags, "a_dims:", z["a_dims"].tolist(), "b_dims:", z["b_dims"].tolist(), "selftest:", ok)
assert ok, "Self-test failed!"
