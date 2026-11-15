"""Bounded, disposable reproduction of the R-Drop graph failure.

Same seed/data stream/LR schedule as the failed alpha0 job, but no validation,
checkpoint, or score. The source is transformed privately and saved here.
Optional synchronization and allocator churn are diagnostics, not a fix.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TORCH_NT']='2'
os.environ['CX_FASTSCAN']='1'
os.environ['CX_NOPIN']='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path('/workspace/cx');RD=Path(__file__).resolve().parent.parent;HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--batches',type=int,default=1500)
ap.add_argument('--sync',type=int,choices=(0,1),default=1)
ap.add_argument('--churn-mb',type=int,default=16)
ap.add_argument('--variant',choices=('original','private_pool','clear_last_o'),default='original')
ap.add_argument('--tag',required=True)
args=ap.parse_args()
assert 1<=args.batches<=1600
run=HERE/args.tag;run.mkdir(exist_ok=False)
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(RD));sys.path.insert(0,str(ROOT/'handoff/nov09_pipeline'))
os.chdir(ROOT)
import torch
from method import two_view_loss,GRAPH_BODY
from precision import install_precision
install_precision('control',True)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
state={'batch':-1,'chunk':-1,'phase':'initializing'}
start=time.monotonic()
manifest={'args':vars(args),'source_hashes':{str(p):sha(p) for p in [ROOT/'train.py',ROOT/'common.py',ROOT/'linscan.py',RD/'method.py',RD/'train_rdrop.py']},
          'pid':os.getpid(),'no_validation':True,'no_checkpoints':True,'new_sequence_every_20_steps':True}
(run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def mark(phase,batch,chunk):
    state.update(phase=phase,batch=int(batch),chunk=int(chunk))

def batch_start(batch,item):
    state.update(phase='batch_start',batch=int(batch),chunk=-1,sequence_ids=item[-1].tolist())
    if args.churn_mb:
        # Deterministic, no RNG consumption. Changes temporary allocation sizes
        # while the long-lived graph inputs/outputs remain allocated.
        n=(1+batch%args.churn_mb)*1024*1024
        tmp=torch.empty(n,dtype=torch.uint8,device='cuda');tmp.fill_(batch%251);del tmp
    if batch%20==0:
        (run/'progress.json').write_text(json.dumps({**state,'elapsed_s':time.monotonic()-start},indent=2)+'\n')

source=(ROOT/'train.py').read_text()
needle='a = ap.parse_args()'
source=source.replace(needle,needle+'''
assert a.graph==1 and a.nb==15 and a.dist==1 and a.amp==1
assert a.kd==0 and not a.rblab and not a.tick and not a.crps
assert a.odrop==.1 and a.drop==0 and a.fdrop==0
assert a.unmix==1 and a.cell=='mingru-H192'
''')
needle='odrop=a.odrop, innoise=a.innoise';assert source.count(needle)==1
source=source.replace(needle,'innoise=a.innoise')
lo=source.index('        def _body(s, first):');hi=source.index('        def batch(s, x, y, w, M2, tch, rbl, kdr, yce=None):',lo)
source=source[:lo]+GRAPH_BODY+source[hi:]
needle='for b in range(nb):';assert source.count(needle)==1
source=source.replace(needle,'for b in range(min(nb, DBG_BATCHES)):')
needle='        q.put(item)\n    q.put(None)\nq = queue.Queue(6)';assert source.count(needle)==1
source=source.replace(needle,'        item.append(idx.copy())\n'+needle)
needle='    item = q.get()';assert source.count(needle)==1
source=source.replace(needle,needle+'\n    dbg_batch_start(b,item)')
needle="    if (b + 1) % max(1, nb // (a.evals or int(max(4, a.epochs * 2)))) == 0 or b == nb - 1:"
assert source.count(needle)==1
source=source.replace(needle,'    if False:  # diagnostic: no validation or saved checkpoints')
needle='                s._load(c, F); g, l, gr = s.g[c == 0]; g.replay()'
assert source.count(needle)==1
source=source.replace(needle,'''                dbg_mark('load',b,c)
                s._load(c,F)
                if DBG_SYNC: torch.cuda.synchronize()
                dbg_mark('graph_replay',b,c)
                g,l,gr=s.g[c==0];g.replay()
                if DBG_SYNC: torch.cuda.synchronize()
                dbg_mark('optimizer',b,c)''')
needle='                opt.step(); sched.step(); _swalr(); tl += l'
assert source.count(needle)==1
source=source.replace(needle,needle+'\n                if DBG_SYNC: torch.cuda.synchronize()')
if args.variant=='private_pool':
    needle='with torch.cuda.graph(g, pool=pool, capture_error_mode=\'thread_local\')'
    assert source.count(needle)==1
    source=source.replace(needle,"with torch.cuda.graph(g, capture_error_mode='thread_local')")
elif args.variant=='clear_last_o':
    needle='            ns = detach(ns)\n            loss.backward()'
    assert source.count(needle)==1
    source=source.replace(needle,'            ns = detach(ns)\n            model.last_o = None\n            loss.backward()')
    needle='                torch.cuda.current_stream().wait_stream(st)'
    assert source.count(needle)==1
    source=source.replace(needle,needle+'\n                model.last_o = None\n                del l, ns')

(run/'transformed_train.py').write_text(source)
manifest['transformed_sha256']=hashlib.sha256(source.encode()).hexdigest()
(run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
sys.argv=['stress_reproduce.py','--name','DIAGNOSTIC_ONLY','--seed','300','--addvalid','v1','--vrep','0',
          '--cell','mingru-H192','--layers','2','--hid','192','--bs','16','--chunk','1000','--epochs','8',
          '--kd','0','--unmix','1','--sside','48','--hier','128','--lr','.001','--dist','1',
          '--fast','1','--graph','1','--maskw','data/train_pm.npy','--evals','4','--odrop','.1','--amp','1']
ns=dict(__name__='__main__',__file__=str(ROOT/'train.py'),two_view_loss=two_view_loss,RD_ALPHA=0.,
        DBG_BATCHES=args.batches,DBG_SYNC=bool(args.sync),dbg_mark=mark,dbg_batch_start=batch_start)
try:
    exec(compile(source,str(run/'transformed_train.py'),'exec'),ns)
    torch.cuda.synchronize()
except BaseException as e:
    result={'status':'FAILED','exception':repr(e),'traceback':traceback.format_exc(),**state,'elapsed_s':time.monotonic()-start}
    (run/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    raise
else:
    result={'status':'PASS',**state,'batches':args.batches,'optimizer_steps':args.batches*20,
            'elapsed_s':time.monotonic()-start,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,
            'warning':'A successful bounded run does not prove absence of a rare lifetime/race defect.'}
    (run/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
