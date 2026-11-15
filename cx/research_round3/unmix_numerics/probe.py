"""Isolated numerical experiment; no production edits, labels or validation data.

Compute W(g(x)-g(previous)) before rounding, rather than subtracting two
rounded Wg vectors. Use double precision only in this small discontinuous
feature extractor; neural weights and recurrent arithmetic remain unchanged.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TORCH_NT'):
    os.environ[name] = '1'
os.environ['CX_FASTSCAN'] = '0'
import ctypes, hashlib, importlib.util, json, shutil, subprocess, sys, time, types
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = ROOT / 'research_round3/confirmation_hold400/common_frozen.py'
EXPECTED = '59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1'
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(FROZEN) == EXPECTED
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'cmg'))
spec = importlib.util.spec_from_file_location('common', FROZEN)
common = importlib.util.module_from_spec(spec)
sys.modules['common'] = common
spec.loader.exec_module(common)
from pack import pack16x, CMinGRU16X


def stable_forward(self, x, prev):
    xp = torch.cat([prev[:, None], x[:, :-1]], 1)
    outs = []
    for i, (lo, hi), K, a, b in self.blocks:
        # Export stores endpoints as float32. Canonicalize once so both
        # implementations interpolate on the exact same knots in float64.
        a, b = float(np.float32(a)), float(np.float32(b))
        def g(z):
            sl, cum = getattr(self, f'sl{i}').double(), getattr(self, f'cum{i}').double()
            u = ((z.double() - a) / (b - a) * K).clamp(0, K - 1e-4)
            j = u.floor().long()
            ar = torch.arange(z.shape[-1], device=z.device).expand_as(j)
            return cum[ar, j] + (u-j) * sl[ar, j] * (b-a) / K
        gx, gp = g(x[..., lo:hi]), g(xp[..., lo:hi])
        W = getattr(self, f'W{i}').double()
        s = (gx @ W.T).float()
        ds = ((gx-gp) @ W.T).float()
        e = ds.abs()
        mx, am = e.max(-1, keepdim=True)
        oh = torch.zeros_like(ds).scatter_(-1, am, 1.0) * (mx > 1e-4) * torch.sign(ds)
        dom = e.square().max(-1, keepdim=True)[0] / (e.square().sum(-1, keepdim=True) + 1e-12)
        outs += [((s-getattr(self,f'mu{i}'))/getattr(self,f'sd{i}')).clamp(-5,5),
                 (ds/getattr(self,f'dsd{i}')).clamp(-5,5), oh, oh*dom]
    return torch.cat(outs, -1).to(x.dtype)


C_FUNCTION = r'''
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math")
static const float *unmix(const float *F, const float *x, const float *prev, int first, float *sprev, float *o) {
    for (int bk = 0; bk < 4; bk++) {
        int lo=(int)F[0], K=(int)F[1]; double a=F[2], b=F[3]; F+=4;
        const float *cum=F, *sl=F+11*(K+1), *W=sl+11*K, *mu=W+121, *sd=mu+11, *dsd=sd+11; F=dsd+11;
        double gx[11], dg[11]; float s[11], ds[11], mx=0.f, se=0.f; int am=0;
        for (int c=0; c<11; c++) {
            double v[2];
            for (int k=0; k<2; k++) {
                double xx=(k==0 || first) ? x[lo+c] : prev[lo+c];
                double u=(xx-a)/(b-a)*K;
                if(u<0.)u=0.; if(u>K-1e-4)u=K-1e-4;
                int j=(int)u; double fr=u-j;
                v[k]=cum[c*(K+1)+j] + fr*(double)sl[c*K+j]*(b-a)/K;
            }
            gx[c]=v[0]; dg[c]=v[0]-v[1];
        }
        for(int r=0;r<11;r++) {
            double sv=0., dv=0.;
            for(int c=0;c<11;c++){sv+=(double)W[r*11+c]*gx[c]; dv+=(double)W[r*11+c]*dg[c];}
            s[r]=(float)sv; ds[r]=(float)dv;
            float e=fabsf(ds[r]); se+=e*e; if(e>mx){mx=e;am=r;}
        }
        float dom=mx*mx/(se+1e-12f), *ob=o+44*bk;
        for(int r=0;r<11;r++) {
            float v=(s[r]-mu[r])/sd[r]; ob[r]=v>5.f?5.f:(v < -5.f ? -5.f:v);
            float d=ds[r]/dsd[r]; ob[11+r]=d>5.f?5.f:(d < -5.f ? -5.f:d);
            float oh=(r==am && mx>1e-4f)?(ds[r]>0.f?1.f:(ds[r]<0.f?-1.f:0.f)):0.f;
            ob[22+r]=oh; ob[33+r]=oh*dom;
        }
    }
    return F;
}
#pragma GCC pop_options
void um_features(const float *F, const float *x, const float *prev, float *out) {
    unmix(F,x,prev,0,0,out);
}
'''


def build():
    source = (ROOT/'cmg/mgu16x.c').read_text()
    start, end = source.index('static const float *unmix('), source.index('static inline float guard(')
    patched = source[:start] + C_FUNCTION + '\n' + source[end:]
    before = 'if (m == 0) {\n            for (int i = 0; i < NF; i++) {'
    after = 'if (m == 0) {\n            if (U) F = unmix(F, x, prev, is_first, sprev, in + 2 * NF);\n            for (int i = 0; i < NF; i++) {'
    assert patched.count(before) == 1
    patched = patched.replace(before, after)
    oldcall = '            if (U) F = unmix(F, x, is_first, sprev, in + 2 * NF);\n'
    assert patched.count(oldcall) == 1
    patched = patched.replace(oldcall, '')
    (HERE/'mgu16x_stable.c').write_text(patched)
    shutil.copyfile(ROOT/'cmg/mgu16x.c', HERE/'mgu16x_original.c')
    for version in ('stable', 'original'):
        cmd=['gcc','-O3','-mavx2','-mfma','-mf16c','-ffast-math','-shared','-fPIC',
             '-o',str(HERE/f'{version}.so'),str(HERE/f'mgu16x_{version}.c'),'-lm']
        subprocess.run(cmd, check=True, capture_output=True)


def err(a,b):
    d=np.asarray(a,np.float64)-np.asarray(b,np.float64)
    return dict(max_abs=float(abs(d).max()),rmse=float(np.sqrt(np.mean(d*d))),
                p999=float(np.quantile(abs(d),.999)),rows_gt_01=int((abs(d).max(-1)>.01).sum()),
                finite=bool(np.isfinite(a).all()))


def cstream(engine,x):
    result=[]
    for seq in x:
        engine.reset();result.append(np.stack([engine.step(row) for row in seq]))
    return np.stack(result)


@torch.inference_mode()
def tstream(model,x):
    result=[]
    for seq in x:
        state=None;parts=[]
        for row in seq:
            p,state=model(torch.from_numpy(row[None,None]),state)
            parts.append(p[0,0,:2].numpy().copy())
        result.append(np.stack(parts))
    return np.stack(result)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    protocol={'common_sha256':sha(FROZEN),'kernel_sha256':sha(ROOT/'cmg/mgu16x.c'),
              'script_sha256':sha(__file__),'inputs':'Train0..3 first1000 rows, plus Train4..35 for feature-only replication',
              'targets_read':False,'V1_or_V2_read':False,'training':False,'gpu_used':False,
              'production_changed':False,'hypothesis':'FP64 interpolation and delta-before-projection stabilize hard argmax without changing its mathematical definition.',
              'tolerances':{'torch_batch_stream_max':.001,'C_torch_max':.01,'reset':0.},
              'note':'Arithmetic changes can change old-model predictions at near ties; this is not a score claim.'}
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2))
    build()
    x=np.asarray(np.load(ROOT/'data/train_x.npy',mmap_mode='r')[:4,:1000],np.float32)
    paths={'source':ROOT/'runs/LE8TM_s700_last.pt',
           'candidate':ROOT/'research_round3/global_correlation/alpha_0.001_anchor0.01_s81103_LE8TM_s700_last/epoch3.pt'}
    result={'protocol':protocol,'models':{}}
    preds={}
    for name,path in paths.items():
        ck=torch.load(path,map_location='cpu',weights_only=False)
        model=common.Net(ck['dscale'],**ck['cfg']).eval();model.load_state_dict(ck['sd'])
        model.feat.um.forward=types.MethodType(stable_forward,model.feat.um)
        packed=pack16x(str(path))
        engines={v:CMinGRU16X(str(HERE/f'{v}.so'),[packed]) for v in ('original','stable')}
        ts=time.perf_counter();stream=tstream(model,x)
        with torch.inference_mode():
            batch=model(torch.from_numpy(x),None)[0][...,:2].numpy()
            st=None;parts=[]
            for lo in range(0,1000,127):
                p,st=model(torch.from_numpy(x[:,lo:lo+127]),st);parts.append(p[...,:2].numpy())
            chunk=np.concatenate(parts,1)
        cs={k:cstream(v,x) for k,v in engines.items()}
        reset=err(cstream(engines['stable'],x[:1]),cs['stable'][:1])['max_abs']
        timing={k:[] for k in engines}
        for it in range(9):
            for k in (('original','stable') if it%2==0 else ('stable','original')):
                t=time.perf_counter();cstream(engines[k],x)
                timing[k].append((time.perf_counter()-t)*1e6/4000)
        r={'checkpoint_sha256':sha(path),'torch_batch_vs_stream':err(batch,stream),
           'torch_chunk127_vs_stream':err(chunk,stream),'C_vs_torch_stream':err(cs['stable'],stream),
           'C_new_vs_original':err(cs['stable'],cs['original']),'reset_error':reset,
           'timing_us':{k:{'median':float(np.median(v)),'values':v} for k,v in timing.items()},
           'paired_slowdown':float(np.median(np.asarray(timing['stable'])/timing['original'])),
           'seconds':time.perf_counter()-ts}
        r['passed']=r['torch_batch_vs_stream']['max_abs']<.001 and r['torch_chunk127_vs_stream']['max_abs']<.001 and r['C_vs_torch_stream']['max_abs']<.01 and reset==0
        result['models'][name]=r
        preds[name+'_torch']=stream;preds[name+'_c']=cs['stable']
        print(name,json.dumps(r),flush=True)
    # Broader independent input-only check of the discontinuous feature extractor.
    xx=np.asarray(np.load(ROOT/'data/train_x.npy',mmap_mode='r')[4:36,:1000],np.float32)
    pp=np.concatenate([xx[:,:1],xx[:,:-1]],1)
    with torch.inference_mode():
        feat=stable_forward(model.feat.um,torch.from_numpy(xx),torch.from_numpy(xx[:,0])).numpy()
    F=packed[0][0];Fum=np.ascontiguousarray(F[112+packed[1][9]:])
    lib=ctypes.CDLL(str(HERE/'stable.so'));fn=lib.um_features
    ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');fn.argtypes=[ptr,ptr,ptr,ptr];fn.restype=None
    cf=np.empty_like(feat)
    for i in range(len(xx)):
        for t in range(xx.shape[1]):fn(Fum,xx[i,t],pp[i,t],cf[i,t])
    ohidx=np.concatenate([np.arange(44*k+22,44*k+33) for k in range(4)])
    result['feature_replication']={'rows':int(xx.shape[0]*xx.shape[1]),'C_vs_torch':err(cf,feat),
                                   'onehot_disagree_rows':int((cf[...,ohidx]!=feat[...,ohidx]).any(-1).sum())}
    result['production_kernel_unchanged']=sha(ROOT/'cmg/mgu16x.c')==protocol['kernel_sha256']
    np.savez_compressed(HERE/'predictions.npz',**preds)
    (HERE/'results.json').write_text(json.dumps(result,indent=2))
    print('FEATURE_REPLICATION',json.dumps(result['feature_replication']),flush=True)


if __name__=='__main__':main()
