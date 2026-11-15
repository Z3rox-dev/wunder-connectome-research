"""Frozen train-only backbone; sampled sparse-joint-vs-independent head experiment.
Never imports existing executable research scripts; never modifies production files.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[k]='1'
os.environ['CX_FASTSCAN']='1'
import argparse,ast,hashlib,json,time,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/workspace/cx')
from common import Net,load,splits,D,L,WARM,EDGES
OUT=Path(__file__).resolve().parent
CK=Path('/workspace/cx/runs/LE8TM_s700_last.pt')
K=160

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def extract():
    if (OUT/'cache_ready.json').exists():return
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.35)
    ck=torch.load(CK,map_location='cpu',weights_only=False)
    model=Net(ck['dscale'],**ck['cfg']).cuda().eval()
    model.load_state_dict(ck['sd'])
    for p in model.parameters():p.requires_grad_(False)
    sp=splits();rng=np.random.RandomState(718)
    train_ids=np.sort(rng.choice(sp['fit'],512,replace=False))
    valid_ids=np.arange(1873)
    nr=len(train_ids)+len(valid_ids)
    specs={'h':((nr,K,192),'float16'),'logits':((nr,K,2,15),'float16'),
           'pred':((nr,K,2),'float32'),'y':((nr,K,2),'float32'),
           'weight':((nr,K),'float32'),'row':((nr,K),'int32'),
           'seq':((nr,),'int32'),'regime':((nr,),'int8'),'split':((nr,),'int8')}
    ar={k:np.lib.format.open_memmap(OUT/f'{k}.npy',mode='w+',dtype=d,shape=s) for k,(s,d) in specs.items()}
    # fit=0 for train,1 for V1inner-fit,2 V1inner-tune,3 outer V2
    v1p=np.random.RandomState(91339).permutation(sp['v1']); vfit=v1p[:624];vtune=v1p[624:]
    vflag=np.full(1873,3);vflag[vfit]=1;vflag[vtune]=2
    t0=time.time();offset=0
    for part,ids in [('train',train_ids),('valid',valid_ids)]:
        X,Y=load(part)
        M=np.load(D+('train_pm.npy' if part=='train' else 'valid_m.npy'),mmap_mode='r')
        u=np.load(D+part+'_unit.npy');reg=np.abs(u[:,None]-np.array([.125,.241,.469,.657])).argmin(1)
        for b in range(0,len(ids),8):
            bi=ids[b:b+8];dest=np.arange(offset+b,offset+b+len(bi)); row=np.zeros((len(bi),K),int)
            weights=np.zeros((len(bi),K),np.float32)
            for j,s in enumerate(bi):
                rg=np.random.RandomState(311000+s+(100000 if part=='valid' else 0))
                if part=='train':
                    w=np.asarray(M[s,WARM:],np.float64)+.1
                    rr=rg.choice(L-WARM,K,replace=False,p=w/w.sum())+WARM
                    # Sampling without replacement; near-PPS approximation at <=0.8% row fraction.
                    row[j]=np.sort(rr);weights[j]=w.sum()/K
                else:
                    avail=np.flatnonzero(M[s,WARM:])+WARM
                    if len(avail)==0:continue
                    rr=rg.choice(avail,K,replace=len(avail)<K)
                    row[j]=np.sort(rr);weights[j]=len(avail)/K
            ar['row'][dest]=row;ar['weight'][dest]=weights;ar['seq'][dest]=bi
            ar['regime'][dest]=reg[bi];ar['split'][dest]=0 if part=='train' else vflag[bi]
            ar['y'][dest]=np.asarray(Y[bi])[np.arange(len(bi))[:,None],row]
            x_np=np.asarray(X[bi],np.float32)
            st=None
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for t in range(0,L,1000):
                    x=torch.from_numpy(x_np[:,t:t+1000]).cuda()
                    out,st=model(x,st)
                    for j,s in enumerate(bi):
                        kk=np.flatnonzero((row[j]>=t)&(row[j]<t+1000))
                        if len(kk)==0:continue
                        rr=torch.as_tensor(row[j,kk]-t,device='cuda')
                        ar['h'][dest[j],kk]=model.last_o[j,rr].float().cpu().numpy().astype(np.float16)
                        ar['logits'][dest[j],kk]=out[j,rr,2:].reshape(-1,2,15).float().cpu().numpy().astype(np.float16)
                        ar['pred'][dest[j],kk]=out[j,rr,:2].float().cpu().numpy()
            if b%128==0:print('EXTRACT',part,b,len(ids),'seconds',round(time.time()-t0,1),'gpu_peak_GB',round(torch.cuda.max_memory_allocated()/1e9,3),flush=True)
        offset+=len(ids)
    for a in ar.values():a.flush()
    meta={'backbone':str(CK),'backbone_sha256':sha(CK),'backbone_log':str(Path('/workspace/cx/logs/LE8TM_s700.log')),'cfg':ck['cfg'],
          'historical_note':'vrep=0,kd=0,look empty; fixed _last checkpoint; historical V2 evaluations existed but this experiment never selects on V2',
          'train_sequences':train_ids.tolist(),'v1_fit':sorted(vfit.tolist()),'v1_tune':sorted(vtune.tolist()),'v2':sp['v2'].tolist(),
          'rows_per_sequence':K,'train_sampling':'512 train sequences; 160 PPS rows weighted .1+estimated_mask, without replacement approx inverse-probability weights',
          'valid_sampling':'160 uniformly sampled officially scored rows per sequence; count/160 row weights',
          'gpu_peak_bytes':torch.cuda.max_memory_allocated(),'extraction_seconds':time.time()-t0}
    (OUT/'cache_ready.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('CACHE READY',meta['extraction_seconds'],flush=True)

if __name__=='__main__':
    extract()
