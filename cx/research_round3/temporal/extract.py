"""Causal event-vs-row hidden memories; never extracts new V2 features."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):os.environ[n]='1'
os.environ['CX_FASTSCAN']='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np,torch
ROOT=Path('/workspace/cx');OUT=Path(__file__).resolve().parent;CACHE=ROOT/'research_round2/joint_head'
sys.path.insert(0,str(ROOT))
from common import Net,load,splits
LAGS=np.array([0,1,2,4,8,16,32,64]);K=160;DIM=32

def main():
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.10);start=time.time()
 src={n:np.load(CACHE/f'{n}.npy',mmap_mode='r') for n in ['h','split','row','seq']}
 ids=np.flatnonzero(src['split']<=2);trainids=np.flatnonzero(src['split']==0)
 h=np.asarray(src['h'][trainids],np.float32).reshape(-1,192);mu=h.mean(0);sd=h.std(0).clip(.05);z=(h-mu)/sd
 cov=z.T@z/len(z);e,u=np.linalg.eigh(cov);order=np.argsort(e)[::-1][:DIM];basis=(u[:,order]/np.sqrt(e[order]).clip(.1)).astype(np.float32)
 np.savez(OUT/'projection.npz',mu=mu,sd=sd,basis=basis,eigenvalues=e[order],source_indices=ids)
 shape=(len(ids),K,2,8,DIM);bytes_est=np.prod(shape)*2+len(ids)*K*2*8*(2+1)
 assert bytes_est<350_000_000,bytes_est
 memory=np.lib.format.open_memmap(OUT/'memory.npy',mode='w+',dtype='float16',shape=shape)
 ages=np.lib.format.open_memmap(OUT/'ages.npy',mode='w+',dtype='float16',shape=(len(ids),K,2,8))
 valid=np.lib.format.open_memmap(OUT/'valid.npy',mode='w+',dtype='bool',shape=(len(ids),K,2,8))
 meta=json.loads((CACHE/'cache_ready.json').read_text());ck=torch.load(meta['backbone'],map_location='cpu',weights_only=False)
 assert hashlib.sha256(Path(meta['backbone']).read_bytes()).hexdigest()==meta['backbone_sha256']
 model=Net(ck['dscale'],**ck['cfg']).cuda().eval();model.load_state_dict(ck['sd']);model.requires_grad_(False)
 mt=torch.tensor(mu,device='cuda');st=torch.tensor(sd,device='cuda');bt=torch.tensor(basis,device='cuda')
 max_anchor_error=0.;future_error=0;part_counts={}
 for part in ['train','valid']:
  dests=np.flatnonzero((src['split'][ids]==0) if part=='train' else (src['split'][ids]>0));X,_=load(part);part_counts[part]=len(dests)
  for b in range(0,len(dests),8):
   ds=dests[b:b+8];rawids=ids[ds];seq=np.asarray(src['seq'][rawids]);rows=np.asarray(src['row'][rawids]);xnp=np.asarray(X[seq],np.float32)
   hs=[];state=None
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    for t in range(0,20000,1000):
     _,state=model(torch.from_numpy(xnp[:,t:t+1000]).cuda(),state)
     # Project in float32 outside mixed precision for stable cached coordinates.
     with torch.autocast('cuda',enabled=False):pc=((model.last_o.float()-mt)/st)@bt
     hs.append(pc.cpu().numpy())
   pc=np.concatenate(hs,1)
   expected=((np.asarray(src['h'][rawids],np.float32)-mu)/sd)@basis
   max_anchor_error=max(max_anchor_error,float(np.max(np.abs(pc[np.arange(len(ds))[:,None],rows]-expected))))
   for j,dest in enumerate(ds):
    rr=rows[j];events=np.flatnonzero(xnp[j,:,110]<-5)
    ranks=np.searchsorted(events,rr,side='right')-1
    ei=ranks[:,None]-np.arange(8)[None,:];ok=ei>=0
    eventrows=events[np.maximum(ei,0)] if len(events) else np.zeros_like(ei)
    ri=rr[:,None]-LAGS[None,:];rok=ri>=0
    for mode,ind,mask in [(0,eventrows,ok),(1,ri,rok)]:
     ind=np.maximum(ind,0);future_error+=int(np.any(ind[mask]>np.broadcast_to(rr[:,None],ind.shape)[mask]))
     val=pc[j,ind];val[~mask]=0
     memory[dest,:,mode]=val.astype(np.float16)
     ages[dest,:,mode]=np.where(mask,np.log1p(np.maximum(rr[:,None]-ind,0))/8,0).astype(np.float16)
     valid[dest,:,mode]=mask
   if b%128==0:print('EXTRACT',part,b,len(dests),'sec',round(time.time()-start,1),'gpu_peak',torch.cuda.max_memory_allocated(),flush=True)
 for a in [memory,ages,valid]:a.flush()
 assert future_error==0
 result={'source_indices':ids.tolist(),'source_backbone_sha256':meta['backbone_sha256'],'part_counts':part_counts,'PCA_fit_sequences':len(trainids),'source_rows_per_sequence':K,'bytes':int(bytes_est),'seconds':time.time()-start,'future_event_count':future_error,'projected_current_hidden_max_error_vs_original_cache':max_anchor_error,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'train_hold_disjoint':not bool(set(np.asarray(src['seq'][trainids]).tolist())&set(splits()['hold'].tolist())),'V2_new_features_extracted':0}
 (OUT/'cache_ready.json').write_text(json.dumps(result,indent=2)+'\n');print('DONE',json.dumps(result|{'source_indices':'omitted'}),flush=True)
if __name__=='__main__':main()
