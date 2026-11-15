"""One full-row outer evaluation of PRESELECTED r3 heads; no refitting or V2 selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[k]='1'
os.environ['CX_FASTSCAN']='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/workspace/cx')
from common import Net,load,splits,D,L,WARM
from train_r3_heads_matched import Head,ms,OUT,DEVICE

def moments(y,p,mask):
    y=np.clip(y.astype(np.float64),-2,2);p=np.clip(p.astype(np.float64),-2,2);w=np.abs(y)*mask[:,:,None]
    return np.stack([w.sum(1),(w*y).sum(1),(w*p).sum(1),(w*y*y).sum(1),(w*p*p).sum(1),(w*y*p).sum(1)],-1)

def main():
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.35)
    archive=torch.load(OUT/'matched_r3_heads_selected.pt',map_location='cpu',weights_only=False)
    selection=archive['selection'];tables={k:v.cuda() for k,v in archive['tables'].items()}
    heads={}
    for kind,ss in archive['states'].items():
        heads[kind]=[]
        for sd in ss:
            h=Head(kind,tables);h.load_state_dict(sd);h.eval();heads[kind].append(h)
    meta=json.loads((OUT/'cache_ready.json').read_text());ck=torch.load(meta['backbone'],map_location='cpu',weights_only=False)
    model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd'])
    tab=np.load(OUT/'fit_tables.npz');mu=torch.tensor(tab['h_mu'],device=DEVICE);sd=torch.tensor(tab['h_sd'],device=DEVICE)
    X,Y=load('valid');M=np.load(D+'valid_m.npy',mmap_mode='r');unit=np.load(D+'valid_unit.npy');reg=np.abs(unit[:,None]-np.array([.125,.241,.469,.657])).argmin(1)
    ids=np.array(meta['v2']);names=['original','independent','sparse_joint'];stats=np.zeros((3,len(ids),2,6),np.float64)
    previous=np.load(OUT/'full_v2_moments.npz')
    if not np.array_equal(previous['seq'],ids):raise ValueError('Wrong reused sequence order')
    oldarchive=torch.load(OUT/'r3_heads_selected.pt',map_location='cpu',weights_only=False)
    for old,new in zip(oldarchive['states']['sparse_joint'],archive['states']['sparse_joint']):
        if any(not torch.equal(old[k],new[k]) for k in old):raise ValueError('Joint head changed; cannot reuse')
    if oldarchive['selection']['selections']['sparse_joint']!=selection['selections']['sparse_joint']:raise ValueError('Joint mixture changed')
    stats=np.array(previous['moments'])
    positions=np.flatnonzero(reg[ids]==3);runids=ids[positions]
    stats[1,positions]=0
    t0=time.time();rows=int(np.asarray(M[ids])[:,WARM:].sum())
    with torch.inference_mode():
        for b in range(0,len(runids),8):
            bi=runids[b:b+8];pos=positions[b:b+8];xx=np.asarray(X[bi],np.float32);yy=np.asarray(Y[bi]);mask=np.array(M[bi]);mask[:,:WARM]=False
            st=None
            for t in range(0,L,1000):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out,st=model(torch.from_numpy(xx[:,t:t+1000]).cuda(),st)
                origin=out[...,:2].float();preds={'original':origin}
                r=torch.tensor(reg[bi],device=DEVICE)[:,None].expand(-1,out.shape[1]).reshape(-1)
                h=torch.clamp((model.last_o.float().half().float().reshape(-1,192)-mu)/sd,-8,8)
                lg=out[...,2:].float().half().float().reshape(-1,2,15)
                for kind,hh in [('independent',heads['independent'])]:
                    pr=sum(head(h,lg,r)[0] for head in hh)/len(hh);pr=pr.reshape(*origin.shape)
                    alpha=selection['selections'][kind]['alpha']
                    pp=(1-alpha)*origin+alpha*pr
                    pp[torch.tensor(reg[bi]!=3,device=DEVICE)]=origin[torch.tensor(reg[bi]!=3,device=DEVICE)]
                    preds[kind]=pp
                for k,name in [(1,'independent')]:stats[k,pos]+=moments(yy[:,t:t+1000],preds[name].cpu().numpy(),mask[:,t:t+1000])
            if b%128==0:print('FULL V2',b,len(ids),'seconds',round(time.time()-t0,1),flush=True)
    result={'scope':'all official scored rows of937 outerV2 sequences; same V1selected epoch20 alpha.25; no refit',
            'scored_rows':rows,'backbone':meta['backbone'],'selection':selection['selections'],
            'reuse':'original and unchanged sparsejoint all937seq moments reused from full_v2_moments; corrected independent recomputed all346r3seq', 'seconds':time.time()-t0,'gpu_peak_bytes':torch.cuda.max_memory_allocated(),'scores':{},'differences':{}}
    for i,name in enumerate(names):
        result['scores'][name]={'global':ms(stats[i].sum(0)),'regimes':{str(r):ms(stats[i,reg[ids]==r].sum(0)) for r in range(4)}}
    rng=np.random.RandomState(91389)
    for ai,bi in [(1,0),(2,0),(2,1)]:
        for group,sel in [('global',np.arange(len(ids))),('r3',np.flatnonzero(reg[ids]==3))]:
            a=stats[ai,sel];b=stats[bi,sel];ds=[]
            for k in range(2000):
                ix=rng.randint(0,len(sel),len(sel));ds.append(ms(a[ix].sum(0))-ms(b[ix].sum(0)))
            result['differences'][f'{names[ai]}_minus_{names[bi]}_{group}']={'delta':ms(a.sum(0))-ms(b.sum(0)),'paired_sequence_bootstrap95':np.quantile(ds,[.025,.975]).tolist()}
    np.savez_compressed(OUT/'matched_full_v2_moments.npz',moments=stats,names=np.array(names),seq=ids,regime=reg[ids])
    (OUT/'matched_full_v2_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
