"""CPU-only, bounded-memory audit of existing teacher artifacts; never trains or writes source data."""
import ast
import hashlib
import json
import os
from pathlib import Path
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

ROOT = Path('/workspace/cx')
OUT = Path(__file__).resolve().parent
files = [
    '/dev/shm/valid_tchE8ARTK.orig.npy',
    '/dev/shm/valid_tchLTARTK.orig.npy',
    '/dev/shm/valid_tchG2A_oof.npy',
    '/dev/shm/valid_tchG2B_oof.npy',
    '/dev/shm/valid_tchE8ARTK.npy',
    '/dev/shm/valid_tchLTARTK.npy',
]
y = np.load(ROOT/'data/valid_y.npy', mmap_mode='r')
m = np.load(ROOT/'data/valid_m.npy', mmap_mode='r')
units = np.load(ROOT/'data/valid_unit.npy')
reg = np.abs(units[:, None] - np.array([.125,.241,.469,.657])[None]).argmin(1)
# Reproduce common.splits without importing torch or any training module.
source = (ROOT/'common.py').read_text()
tree = ast.parse(source)
node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='splits')
namespace={'np':np}
exec(compile(ast.Module(body=[node],type_ignores=[]),'common.splits','exec'),namespace)
sp = namespace['splits']()
is_v2=np.zeros(len(y),bool); is_v2[sp['v2']]=True

def correlation(s):
    sw, sy, sp_, syy, spp, syp = np.moveaxis(s,-1,0)
    cov=syp-sy*sp_/sw
    vy=syy-sy*sy/sw; vp=spp-sp_*sp_/sw
    return cov/np.sqrt(np.maximum(vy*vp,1e-100))

report={'data_shape':list(y.shape),'mask_shape':list(m.shape),
        'metric':'clip(y,p,-2,2); w=abs(clipped_y); WARM=99; official scored mask',
        'split_source':ast.get_source_segment(source,node),
        'split_counts':{'v1':len(sp['v1']),'v2':len(sp['v2'])},'files':{},'logged_candidates':{}}
all_seq_stats={}
for fn in files:
    p=np.load(fn,mmap_mode='r')
    if p.shape != y.shape: raise ValueError((fn,p.shape,y.shape))
    # [partition V1/V2, regime, target, moment]
    stats=np.zeros((2,4,2,6),np.float64)
    seq_stats=np.zeros((len(y),2,6),np.float64)
    for i in range(len(y)):
        sel=np.asarray(m[i,99:],bool)
        yy=np.clip(np.asarray(y[i,99:][sel],np.float64),-2,2)
        pp=np.clip(np.asarray(p[i,99:][sel],np.float64),-2,2)
        w=np.abs(yy)
        if not np.isfinite(pp).all(): raise ValueError(('nonfinite',fn,i))
        seq_stats[i]=np.stack([w.sum(0),(w*yy).sum(0),(w*pp).sum(0),(w*yy*yy).sum(0),(w*pp*pp).sum(0),(w*yy*pp).sum(0)],-1)
        stats[int(is_v2[i]),reg[i]]+=seq_stats[i]
    all_seq_stats[Path(fn).name]=seq_stats
    result={}
    for key,s in [('all',stats.sum(0)),('v1',stats[0]),('v2',stats[1])]:
        c=correlation(s.sum(0)); result[key]={'global':float(c.mean()),'targets':c.tolist(),'side_a':float(correlation(s[:3].sum(0)).mean()),'r3':float(correlation(s[3]).mean()),'regimes':correlation(s).mean(1).tolist()}
    path=Path(fn)
    with path.open('rb') as handle:
        file_sha256=hashlib.file_digest(handle,'sha256').hexdigest()
    report['files'][path.name]={'path':fn,'resolved_path':str(path.resolve()),'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns,'sha256':file_sha256,'scores':result}
    print(path.name,json.dumps(result),flush=True)
routed={}
for suffix,a,b in [('orig','valid_tchE8ARTK.orig.npy','valid_tchLTARTK.orig.npy'),('g2oof','valid_tchG2A_oof.npy','valid_tchG2B_oof.npy'),('prod','valid_tchE8ARTK.npy','valid_tchLTARTK.npy')]:
    routed[suffix]=np.where((reg==3)[:,None,None],all_seq_stats[b],all_seq_stats[a])
report['routed_scores']={}
rng=np.random.RandomState(606)
for tag,idx in [('all',np.arange(len(y))),('v1',sp['v1']),('v2',sp['v2']),('r3_v2',sp['v2'][reg[sp['v2']]==3])]:
    base=routed['orig'][idx]; cand=routed['g2oof'][idx]
    bs=np.array([correlation(cand[sel].sum(0)).mean()-correlation(base[sel].sum(0)).mean() for sel in rng.randint(0,len(idx),(2000,len(idx)))])
    report['routed_scores'][tag]={'n_sequences':len(idx),'orig':float(correlation(base.sum(0)).mean()),'g2oof':float(correlation(cand.sum(0)).mean()),'g2_minus_orig':float(correlation(cand.sum(0)).mean()-correlation(base.sum(0)).mean()),'paired_sequence_bootstrap_95pct':np.quantile(bs,[.025,.975]).tolist(),'bootstrap_fraction_positive':float((bs>0).mean()),'bootstrap_replicates':2000}
print('ROUTED',json.dumps(report['routed_scores']),flush=True)
np.savez_compressed(OUT/'teacher_sequence_moments.npz',regime=reg,is_v2=is_v2,**all_seq_stats)
for stem in ['STE8TK15E_s96','STE8TK15E_T_s96','STE8TK25_T_s197','LE8FTK40_s197','LE8FTK40_s300','LE8FTK40C_s300','LE8F_s96']:
    path=ROOT/'logs'/f'{stem}.log'
    if not path.exists(): continue
    lines=path.read_text().splitlines(); ns=next((s for s in lines if s.startswith('Namespace(')),None)
    entry={}
    if ns:
        expr=ast.parse(ns[:ns.rfind(')')+1],mode='eval').body
        kwargs={a.arg:ast.literal_eval(a.value) for a in expr.keywords}
        keys=['name','addvalid','validonly','teacher','kd','look','rblab','init','seed','epochs','fold']
        entry['arguments']={k:kwargs.get(k) for k in keys}
    ev=[json.loads(s[5:]) for s in lines if s.startswith('EVAL ')]
    if ev:entry['last_eval']=ev[-1]
    report['logged_candidates'][stem]=entry
for fn in ['build_tchg2.py','upgrade_sk3_reg.py','make_csub6_tkspr.py','common.py']:
    report.setdefault('source_sha256',{})[fn]=hashlib.sha256((ROOT/fn).read_bytes()).hexdigest()
(OUT/'teacher_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('SAVED',OUT/'teacher_audit.json',flush=True)
