"""Bounded batch16 graph throughput/memory smoke, never saves trained weights."""
import json
import time
import check_replay as q
from check_replay import torch,np

ids=q.common.splits()['fit'][:16]
item=(np.asarray(q.X[ids],dtype=np.float32),np.asarray(q.Y[ids],dtype=np.float32),
      np.asarray(q.PM[ids],dtype=np.float32))
results={}
for mode in (None,False,True):
    model,opt,_,runner,ns=q.make(mode)
    ns['sched']=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    x,y,m,w,F=q.tensors(item)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):runner.batch(x,y,w,m,None,None,None,yce=y)
    torch.cuda.synchronize();started=time.monotonic()
    for _ in range(10):runner.batch(x,y,w,m,None,None,None,yce=y)
    torch.cuda.synchronize();seconds=time.monotonic()-started
    results[str(mode)]=dict(batch_size=16,warmup_batches=2,timed_batches=10,
        timed_steps=200,seconds=seconds,milliseconds_per_step=1000*seconds/200,
        max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        max_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    print(mode,results[str(mode)],flush=True)
    del model,opt,runner,ns,x,y,m,w,F
    q.clean()
results['note']='Short shared-GPU benchmark while two other training jobs run; no score inference and no saved weights. Timing excludes first40steps/capture. Fresh data IO/evaluation not included.'
(q.HERE/'replay_benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
