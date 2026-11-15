"""Frozen train+V1 checkpoint, causal extraction; total storage preflight <=450MB."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT']:os.environ[k]='1'
os.environ['CX_FASTSCAN']='1'
import sys,json,time,hashlib,shutil
from pathlib import Path
import numpy as np,torch
ROOT=Path('/workspace/cx');OUT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from common import Net,splits
CK=ROOT/'runs/LE8FTK40_s197_last.pt'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def regime(x,clf):
 x=x[:99].astype(np.float64);d=np.abs(np.diff(x,axis=0));f=np.r_[x.mean(0),x.std(0),d.mean(0),(d>1e-6).mean(0)]
 return int(np.argmax((f-clf['mu'])/clf['sd']@clf['coef'].T+clf['b']))
def main():
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.30)
 X=np.load(ROOT/'data/valid_x.npy',mmap_mode='r');Y=np.load(ROOT/'data/valid_y.npy',mmap_mode='r');M=np.load(ROOT/'data/valid_m.npy',mmap_mode='r');sp=splits()
 n1=sum(min(int(M[i,99:].sum()),256) for i in sp['v1']);n2=sum(int(M[i,99:].sum()) for i in sp['v2'])
 estimate=(n1+n2)*200+n2*24+2_000_000
 assert estimate<=450_000_000,('cache and output budget exceeded',estimate)
 assert shutil.disk_usage(OUT).free>estimate+1_000_000_000
 print('STORAGE PREFLIGHT PASSED',dict(v1_rows=n1,v2_rows=n2,all_artifact_upper_bytes=estimate),flush=True)
 units=np.load(ROOT/'data/valid_unit.npy');seqids=np.load(ROOT/'data/valid_seq.npy');clf=np.load(ROOT/'runs/regime_clf.npz');rv=np.array([regime(np.asarray(X[i,:99]),clf) for i in range(len(X))])
 rng=np.random.RandomState(73021);v1p=rng.permutation(sp['v1']);inner_fit=np.sort(v1p[:624]);inner_select=np.sort(v1p[624:]);sw=np.zeros((4,23))
 for r in (0,2):
  xx=[];ss=[]
  for s in inner_fit[rv[inner_fit]==r]:
   y=np.asarray(Y[s]);t=np.flatnonzero((y.max(1)<=0)&(np.arange(len(y))>=99))[::64]
   xx.append(np.c_[np.asarray(X[s,t,:22],np.float64),np.ones(len(t))]);ss.append(-np.round(y[t]/units[s]).sum(1))
  a=np.concatenate(xx);b=np.concatenate(ss);sw[r]=np.linalg.lstsq(a,b,rcond=1e-10)[0]
 np.save(OUT/'spread_v1fit.npy',sw)
 manifest=dict(checkpoint=str(CK),checkpoint_sha256=sha(CK),checkpoint_log=str(ROOT/'logs/LE8FTK40_s197.log'),storage_upper_bytes=estimate,
 ancestry='Logs: Train fit + V1, kd=0, no init, fixed last epoch8. m1r/m0r from Train fit. Unmix unsupervised Train. Legacy train-mask ancestry assumption disclosed.',
 inner_fit=inner_fit.tolist(),inner_select=inner_select.tolist(),v2=sp['v2'].tolist(),
 hypotheses=['affine lambda .001,.01','signed rational by regime lambda .01,.1','signed rational by regime+spread(r0/r2) lambda .01,.1'],
 selection='Inner V1 only, refit selected nonlinear+affine independently on all V1, V2 once. V1 rows seen by backbone; V2 excluded from direct training.',
 bootstrap='whole V2 sequences,2000 draws,seed73022',spread_decoder='inner V1fit touch rows only',causal_regime='train-fitted warmup99 classifier',probability_dtype='float16,renormalize each grid',source_sha256=sha(__file__))
 (OUT/'precommit.json').write_text(json.dumps(manifest,indent=2)+'\n')
 ck=torch.load(CK,map_location='cpu',weights_only=False);model=Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd']);model.eval()
 np.savez(OUT/'base_tables.npz',m1=ck['sd']['m1r'].numpy(),m0=ck['sd']['m0r'].numpy());start=time.time();quant=[]
 for split in ['v1','v2']:
  ids=sp[split];sel=[]
  for s in ids:
   rows=np.flatnonzero(M[s]&(np.arange(X.shape[1])>=99))
   if split=='v1' and len(rows)>256:rows=rows[np.linspace(0,len(rows)-1,256,dtype=int)]
   sel.append(rows)
  offsets=np.r_[0,np.cumsum([len(z) for z in sel])];N=int(offsets[-1]);pr=np.lib.format.open_memmap(OUT/f'{split}_p.npy',mode='w+',dtype='float16',shape=(N,2,40))
  ys=np.empty((N,2),np.float32);rs=np.empty(N,np.int8);ss=np.empty(N,np.int8);seq=np.empty(N,np.int32);step=np.empty(N,np.int32)
  for bi in range(0,len(ids),4):
   bid=ids[bi:bi+4];x=torch.from_numpy(np.asarray(X[bid],np.float32)).cuda();model.tick_r=torch.from_numpy(rv[bid]).cuda();state=None
   for t in range(0,X.shape[1],2000):
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(x[:,t:t+2000],state)
    lg=out[...,2:].view(len(bid),-1,2,40).float();probs=torch.cat([lg[...,:15].softmax(-1),lg[...,15:].softmax(-1)],-1).cpu().numpy()
    if bi==0 and t==0:quant.append(float(np.abs(probs-probs.astype('float16').astype('float32')).max()))
    for j,s in enumerate(bid):
     allrows=sel[bi+j];take=(allrows>=t)&(allrows<t+2000);dest=offsets[bi+j]+np.flatnonzero(take);pr[dest]=probs[j,allrows[take]-t]
   for j,s in enumerate(bid):
    rows=sel[bi+j];sl=slice(offsets[bi+j],offsets[bi+j+1]);r=rv[s];ys[sl]=Y[s,rows];rs[sl]=r;seq[sl]=s;step[sl]=rows
    ss[sl]=np.clip(np.rint(np.asarray(X[s,rows,:22],np.float64)@sw[r,:22]+sw[r,22]).astype(int)-1,0,3) if r in (0,2) else 0
   if bi%64==0:print(split,bi,'/',len(ids),'seconds',round(time.time()-start),'gpu_peak_gb',round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)
  pr.flush();np.savez(OUT/f'{split}_metadata.npz',y=ys,r=rs,spread=ss,seq=seq,step=step,sequence_ids=ids,original_seq_ix=seqids[ids],offsets=offsets);del pr
 manifest.update(extraction_seconds=time.time()-start,cache_quantization_max_probability_error=quant,gpu_peak_gb=torch.cuda.max_memory_allocated()/1e9)
 (OUT/'extraction.json').write_text(json.dumps(manifest,indent=2)+'\n');print('DONE',manifest['extraction_seconds'],flush=True)
if __name__=='__main__':main()
