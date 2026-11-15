"""RT98v = RT98 with a faster kernel on AVX-512 VNNI CPUs (the site's EPYC 9224 is Zen 4).
 - all int8 matvecs of the WorldLOB engine take 8-bit activations (the former int16-activation calls: +-127 instead of +-32767; corr with RT98 .99998)
 - two prebuilt libraries with bit-identical results: mgu16x_avx2.so (as before) and mgu16x_vnni.so (vpdpbusd)
 - the VNNI library is used only if /proc/cpuinfo lists the flags AND a child process loads it and passes the self-test (an illegal instruction would only kill the child)
 - self-test references recomputed for the new arithmetic."""
import numpy as np, os, shutil, importlib.util, ctypes as C, sys, subprocess
W = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/v98/'
src = sys.argv[1] if len(sys.argv) > 1 else W + 'RT98'; out = sys.argv[2] if len(sys.argv) > 2 else W + 'RT98v'
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
shutil.copy(src + '/mgu16x.c', out + '/mgu16x.c'); shutil.copy(W + 'k2/wlob3_c.c', out + '/wlob3_c.c')
base = ['gcc', '-O3', '-mavx2', '-mfma', '-mf16c', '-ffast-math', '-shared', '-fPIC']
subprocess.run(base + ['-o', out + '/mgu16x_avx2.so', out + '/mgu16x.c', out + '/wlob3_c.c', '-lm'], check=True)
subprocess.run(base + ['-mavx512f', '-mavx512bw', '-mavx512vl', '-mavx512dq', '-mavx512vnni', '-mprefer-vector-width=256', '-o', out + '/mgu16x_vnni.so', out + '/mgu16x.c', out + '/wlob3_c.c', '-lm'], check=True)
s = open(src + '/solution.py').read()
a = "import ctypes as C, subprocess, tempfile\n"; assert s.count(a) == 1; s = s.replace(a, "import ctypes as C, subprocess, tempfile, sys\n", 1)
a = "\n\nclass PredictionModel:\n"; assert s.count(a) == 1
s = s.replace(a, '''

def _cpu_has_vnni():
    try:
        fl = ""
        with open("/proc/cpuinfo") as f:
            for ln in f:
                if ln.startswith("flags"):
                    fl = " " + ln.split(":", 1)[1].strip() + " "
                    break
        return all((" " + n + " ") in fl for n in ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512dq")) and ((" avx512_vnni " in fl) or (" avx512vnni " in fl))
    except Exception:
        return False


def _probe_so(path):
    """Load a library and run the self-test in a child process: an unsupported instruction can only kill the child."""
    try:
        code = ("import sys; sys.path.insert(0, %r); import numpy as np, ctypes as C; import solution as s; "
                "z = np.load(s.HERE / 'weights.npz'); l = C.CDLL(%r); s._init_lib(l); sys.exit(0 if (l.wlob3_have_vnni() == 1 and s._selftest(l, z)) else 3)") % (str(HERE), str(path))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120)
        return r.returncode == 0
    except Exception:
        return False


class PredictionModel:
''', 1)
a = "        for so in [HERE / \"mgu16x_avx2.so\"]:\n"; assert s.count(a) == 1
s = s.replace(a, '''        cands = []
        try:
            vn = HERE / "mgu16x_vnni.so"
            if vn.exists() and _cpu_has_vnni() and _probe_so(vn): cands.append(vn)
        except Exception:
            pass
        cands.append(HERE / "mgu16x_avx2.so"); self.kernel = None
        for so in cands:
''', 1)
a = "                if _selftest(l, z):\n                    lib = l; break\n"; assert s.count(a) == 1; s = s.replace(a, "                if _selftest(l, z):\n                    lib = l; self.kernel = so.name; break\n", 1)
a = "    l.wlob3_step.restype = None\n"; assert s.count(a) == 1; s = s.replace(a, a + "    if hasattr(l, \"wlob3_have_vnni\"): l.wlob3_have_vnni.restype = C.c_int\n", 1)
open(out + '/solution.py', 'w').write(s)
z = dict(np.load(src + '/weights.npz')); np.savez(out + '/weights.npz', **z)
spec = importlib.util.spec_from_file_location('solv', out + '/solution.py'); sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol); lib = C.CDLL(out + '/mgu16x_avx2.so'); sol._init_lib(lib)
old = {t: z['ref_' + t].copy() for t in sol._active_tags(z)}
for tag in sol._active_tags(z):
    lib.mg_q8_reset(); lib.wlob3_q8_reset(); e = sol._SideEng(lib, z, tag); e.set_reg(sol._selftest_reg(e, tag)); e.reset(); z['ref_' + tag] = np.stack([e.step(x).copy() for x in z['ref_x']]).astype(np.float32)
    print(tag, 'reference shift max abs', float(np.abs(z['ref_' + tag] - old[tag]).max()))
np.savez(out + '/weights.npz', **z); lib.mg_q8_reset(); lib.wlob3_q8_reset()
print('selftest avx2', sol._selftest(lib, dict(np.load(out + '/weights.npz'))), '| cpu_has_vnni here', sol._cpu_has_vnni()); m = sol.PredictionModel(); print('PredictionModel kernel:', m.kernel)
