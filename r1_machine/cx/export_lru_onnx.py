"""Export a trained LRU checkpoint as a single-row streaming ONNX graph and package a submission that runs it with onnxruntime.
usage: python export_lru_onnx.py <ckpt> <out_dir>"""
import sys, os, zipfile, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
from common import Net, NF


class LRUStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        r = m.rnn; self.Lr = len(r.lrus)
        self.register_buffer('dscale', m.feat.dscale.clone())
        self.inp = r.inp; self.norms = r.norms; self.mlps = r.mlps; self.head = m.head
        self.register_buffer('m1', m.m1.clone()); self.register_buffer('m0', m.m0.clone())
        for i, l in enumerate(r.lrus):
            with torch.no_grad():
                lam = l.lam(); gam = torch.sqrt(1 - lam.abs() ** 2)
                Bc = torch.complex(l.B_re, l.B_im) * gam[:, None]
                self.register_buffer(f'B{i}', torch.cat([Bc.real, Bc.imag], 0).clone())                    # (2N, d)
                self.register_buffer(f'C{i}', torch.cat([l.C_re, -l.C_im], 1).clone())                     # (d, 2N)
                self.register_buffer(f'L1{i}', torch.cat([lam.real, lam.real]).clone()); self.register_buffer(f'L2{i}', torch.cat([-lam.imag, lam.imag]).clone())
                self.register_buffer(f'D{i}', l.D.detach().clone())
        self.N = [l.nu_log.shape[0] for l in r.lrus]; self.C = m.m1.shape[1]

    def forward(self, x, prev, *hs):
        d = ((x - prev) * self.dscale).clamp(-5, 5)
        z = self.inp(torch.cat([x, d], -1)); outs = []
        for i in range(self.Lr):
            N = self.N[i]; h = hs[i]; u = self.norms[i](z)
            bu = u @ getattr(self, f'B{i}').t()
            hn = getattr(self, f'L1{i}') * h + getattr(self, f'L2{i}') * torch.cat([h[:, N:], h[:, :N]], -1) + bu
            y = hn @ getattr(self, f'C{i}').t() + getattr(self, f'D{i}') * u
            z = z + self.mlps[i](torch.nn.functional.gelu(y)); outs.append(hn)
        lg = self.head(z).view(1, 2, self.C); pr = lg.softmax(-1)
        p = (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4)
        return (p,) + tuple(outs)


SOL = '''"""Alfa Connectome submission: streaming deep LRU (state-space) network exported to ONNX, one onnxruntime call per row."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s = ort.InferenceSession(str(Path(__file__).resolve().parent / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.hn = [i.name for i in self.s.get_inputs()][2:]; self.on = [o.name for o in self.s.get_outputs()]
        self.shapes = [tuple(i.shape) for i in self.s.get_inputs()][2:]
        self.seq = None

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=np.float32).reshape(1, -1)
        if data_point.seq_ix != self.seq:
            self.seq = data_point.seq_ix; self.prev = x.copy(); self.h = [np.zeros(s, np.float32) for s in self.shapes]
        feed = {"x": x, "prev": self.prev}
        for n, h in zip(self.hn, self.h): feed[n] = h
        out = self.s.run(self.on, feed)
        self.h = out[1:]; self.prev = x
        if not data_point.need_prediction:
            return None
        y = out[0][0]
        if not (np.isfinite(y).all() and np.abs(y).max() <= 2.0):
            y = np.clip(np.nan_to_num(y, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
        return y.astype(np.float32)
'''

if __name__ == '__main__':
    ckp, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    ck = torch.load(ckp, weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval()
    st = LRUStep(m).eval()
    x = torch.randn(1, NF); hs = [torch.zeros(1, 2 * n) for n in st.N]
    names = ['x', 'prev'] + [f'h{i}' for i in range(st.Lr)]
    torch.onnx.export(st, (x, x.clone(), *hs), os.path.join(out, 'model.onnx'), input_names=names, output_names=['p'] + [f'ho{i}' for i in range(st.Lr)], opset_version=17, dynamo=False)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('solution.py', 'model.onnx'): z.write(os.path.join(out, f), f)
    # parity vs the full torch model on a real validation stretch
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(VX[7][:2000], dtype=np.float32)
    with torch.no_grad(): ref = m(torch.from_numpy(xs[None]))[0][0, :, :2].numpy()
    import onnxruntime as ort
    s = ort.InferenceSession(os.path.join(out, 'model.onnx'), providers=['CPUExecutionProvider'])
    h = [np.zeros((1, 2 * n), np.float32) for n in st.N]; prev = xs[:1]; res = []
    for t in range(2000):
        o = s.run(None, dict(x=xs[t:t + 1], prev=prev, **{f'h{i}': h[i] for i in range(st.Lr)})); h = o[1:]; prev = xs[t:t + 1]; res.append(o[0][0])
    print('parity max |onnx - torch|:', np.abs(np.stack(res) - ref).max(), '| zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
