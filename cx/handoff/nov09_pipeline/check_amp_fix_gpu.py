"""Focused post-application GPU checks for the permanent AMP fix.

DO NOT RUN until all 16 experiment jobs and inference workers have finished.
Requires a mirrored backup of the four pre-patch files. Does not alter source
files, saved checkpoints, datasets, supervisor services, or any other process.
Only temporary in-memory models receive sixteen optimizer updates in total.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime,timezone
import gc
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

ROOT=Path('/workspace/cx')
HERE=ROOT/'handoff/nov09_pipeline'
FILES=['train.py','common.py','handoff/nov09_pipeline/precision.py',
       'handoff/nov09_pipeline/train_truefp32.py']

def module_from_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def graph_source(path,legacy_wrapper_fix=False):
    source=path.read_text()
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='GraphStep')
    source=textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
    if legacy_wrapper_fix:
        old="with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):"
        fixed="with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):"
        assert source.count(old)==1, 'Backup is not the expected legacy GraphStep.'
        source=source.replace(old,fixed)
    return source

def compare_arrays(a,b):
    import numpy as np
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return dict(bit_identical=bool(np.array_equal(a,b)),
        max_abs=float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))))

def compare_states(a,b):
    import torch
    assert a.keys()==b.keys()
    changed=[name for name in a if not torch.equal(a[name],b[name])]
    maximum=max(float((a[name].double()-b[name].double()).abs().max()) for name in a)
    return dict(bit_identical=not changed,max_abs=maximum,changed_tensors=changed)

def wrapper_transform_check(wrapper,train_source,eval_amp):
    """Execute only the wrapper's text transformation, never its training exec."""
    tree=ast.parse(wrapper.read_text())
    start=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='source' for t in n.targets))
    end=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='metadata' for t in n.targets))
    transform=ast.Module(body=tree.body[start:end],type_ignores=[])
    ns=dict(path=train_source,eval_amp=eval_amp)
    exec(compile(transform,str(wrapper)+':transform_only','exec'),ns)
    assert ('if a.tick else None), amp='+str(eval_amp)+'); y = np.asarray(VY[idx])') in ns['source']
    compile(ns['source'],'wrapper_transformed_train','exec')
    return ns['graph_fix_origin']

def gpu_idle_check():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid',
        '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    pids=[int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    if pids:raise RuntimeError('GPU is busy; finish experiment/inference workers first. Active PIDs: '+str(pids))

def run_checks(args,report):
    for name in FILES:
        assert (ROOT/name).exists(),name
        assert (args.backup_dir/name).exists(),'Missing mirrored backup: '+str(args.backup_dir/name)
    fixed="with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):"
    assert fixed in graph_source(ROOT/'train.py'),'Native GraphStep fix has not been applied.'
    train_tree=ast.parse((ROOT/'train.py').read_text())
    evaluate=next(n for n in train_tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    calls=[n for n in ast.walk(evaluate) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='predict']
    assert len(calls)==1
    eval_amp=next(k.value for k in calls[0].keywords if k.arg=='amp')
    assert ast.dump(eval_amp)==ast.dump(ast.parse('bool(a.amp)',mode='eval').body)
    report['train_evaluate_forwards_amp_flag']=True
    gpu_idle_check()

    os.environ['TORCH_NT']='1';os.environ['OMP_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['CX_EVAL_BS']='2'
    sys.path[:0]=[str(ROOT),str(HERE)];os.chdir(ROOT)
    import numpy as np
    import torch
    import common as native
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(9011)
    native.FASTSCAN[0]=True
    legacy=module_from_file('n9_amp_backup_common',args.backup_dir/'common.py')
    legacy.FASTSCAN[0]=True
    assert inspect.signature(native.predict).parameters['amp'].default is True
    assert 'amp' not in inspect.signature(legacy.predict).parameters
    report['native_predict_signature']=str(inspect.signature(native.predict))
    report['gpu_name']=torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    def model(module):
        m=module.Net(ck['dscale'],**ck['cfg']).cuda()
        m.load_state_dict(ck['sd']);m.eval();return m
    newer=model(native);older=model(legacy)
    vx=np.load(ROOT/'data/valid_x.npy',mmap_mode='r')
    unit=np.load(ROOT/'data/valid_unit.npy')
    reg=np.argmin(np.abs(unit[:,None]-np.array([.125,.241,.469,.657])[None]),1)
    ids=np.array([np.flatnonzero(reg==r)[0] for r in range(4)])
    report['prediction_sequence_ids']=ids.tolist()
    kwargs=dict(bs=2,dev='cuda',chunk=1000)
    native_predict=native.predict
    legacy_predict=legacy.predict

    before=legacy_predict(older,vx,ids,**kwargs)
    after=native_predict(newer,vx,ids,**kwargs) # amp omitted: backward-compatible default
    item=compare_arrays(before,after)
    assert item['bit_identical'],item
    report['default_predict_vs_backup']=item

    # Load the actual backed-up precision helper against the backed-up common
    # module. Its old hardcoded autocast-disabled path is the fp32 reference.
    saved=sys.modules['common'];sys.modules['common']=legacy
    try:
        old_helper=module_from_file('n9_amp_backup_precision',
            args.backup_dir/'handoff/nov09_pipeline/precision.py')
    finally:sys.modules['common']=saved
    old_helper.install_precision('full',False)
    old_fp32=legacy.predict(older,vx,ids,**kwargs)
    new_fp32=native_predict(newer,vx,ids,amp=False,**kwargs)
    item=compare_arrays(old_fp32,new_fp32)
    assert item['bit_identical'],item
    report['native_fp32_predict_vs_original_wrapper']=item

    # The updated isolated helper must also work with the fixed core.
    live_helper=module_from_file('n9_amp_live_precision',HERE/'precision.py')
    live_helper.install_precision('control',True)
    control=native.predict(newer,vx,ids,**kwargs)
    item=compare_arrays(control,after);assert item['bit_identical'],item
    report['updated_helper_control_vs_native_default']=item
    live_helper.install_precision('full',False)
    wrapped=native.predict(newer,vx,ids,**kwargs)
    item=compare_arrays(wrapped,new_fp32);assert item['bit_identical'],item
    report['updated_helper_full_vs_native_fp32']=item
    live_helper.install_precision('control',True)
    del newer,older,before,after,old_fp32,new_fp32,control,wrapped
    gc.collect();torch.cuda.empty_cache()

    x,y=native.load('train');pm=np.load(ROOT/'data/train_pm.npy',mmap_mode='r')
    fit=native.splits()['fit']
    cohort_ids=np.random.default_rng(9011).choice(fit,8,replace=False).reshape(2,4)
    batches=[(np.asarray(x[j,:512]),np.asarray(y[j,:512]),np.asarray(pm[j,:512])) for j in cohort_ids]

    def graph_run(module,path,amp,wrapped_legacy=False):
        torch.manual_seed(9011)
        m=model(module);m.train()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01,fused=True)
        schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
        a=SimpleNamespace(amp=int(amp),chunk=256,wcw=1.,mse=.1,tick=0,dist=1.,
            nb=15,crps=0.,kd=0.,maskfloor=.1,rba=1.,kdmf=-1.)
        observed={'head':[],'first_recurrent_linear':[]}
        def hook(key):
            def record(layer,inputs,output):observed[key].append(str(output.dtype))
            return record
        handles=[m.head.register_forward_hook(hook('head')),
            m.rnn.cells[0].lin.register_forward_hook(hook('first_recurrent_linear'))]
        def ce(lg,yy,edges):
            return sum(torch.nn.functional.cross_entropy(lg[:,k],
                torch.bucketize(yy[:,k].contiguous(),edges),reduction='none') for k in range(2))
        ns=dict(torch=torch,a=a,model=m,opt=opt,sched=schedule,_swalr=lambda:None,
            _wcl=module.wcorr_loss,_cel=ce,dev='cuda',CLIP=2.,WARM=99,
            detach=module.detach,edges=torch.tensor(module.EDGES,device='cuda'),
            _tmap=torch.utils._pytree.tree_map)
        exec(compile(graph_source(path,wrapped_legacy),str(path)+':graph_only','exec'),ns)
        step=ns['GraphStep']()
        for xx,yy,ww in batches:
            xx=torch.tensor(xx.astype(np.float32),device='cuda')
            yy=torch.tensor(yy.astype(np.float32),device='cuda').clamp(-2,2)
            mm=torch.tensor(ww.astype(np.float32),device='cuda')
            weight=yy.abs()*(.1+mm)[...,None];weight[:,:99]=0
            step.batch(xx,yy,weight,mm,None,None,None,yce=yy)
        torch.cuda.synchronize()
        expected='torch.bfloat16' if amp else 'torch.float32'
        for key,values in observed.items():
            assert values and set(values)=={expected},(key,values,expected)
        counts=sorted(set(int(state['step']) for state in opt.state.values()))
        assert counts==[4] and schedule.last_epoch==4
        state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        assert all(torch.isfinite(v).all() for v in state.values())
        result=dict(amp=amp,optimizer_steps=counts,scheduler_steps=schedule.last_epoch,
            observed_dtypes={k:sorted(set(v)) for k,v in observed.items()},
            captured_forward_calls={k:len(v) for k,v in observed.items()},graphs=list(step.g))
        for h in handles:h.remove()
        del m,opt,schedule,step,ns,xx,yy,mm,weight
        gc.collect();torch.cuda.empty_cache()
        return state,result

    old_amp1,o1=graph_run(legacy,args.backup_dir/'train.py',True)
    new_amp1,n1=graph_run(native,ROOT/'train.py',True)
    item=compare_states(old_amp1,new_amp1);assert item['bit_identical'],item
    report['graph_amp1_vs_backup']=dict(comparison=item,backup=o1,native=n1)
    old_amp0,o0=graph_run(legacy,args.backup_dir/'train.py',False,wrapped_legacy=True)
    new_amp0,n0=graph_run(native,ROOT/'train.py',False)
    item=compare_states(old_amp0,new_amp0);assert item['bit_identical'],item
    report['graph_amp0_vs_original_wrapper_fix']=dict(comparison=item,legacy_wrapper=o0,native=n0)
    report['graph_amp0_and_amp1_are_distinct']=not compare_states(new_amp0,new_amp1)['bit_identical']
    assert report['graph_amp0_and_amp1_are_distinct']

    transformations={}
    for label,path in [('native',ROOT/'train.py'),('legacy',args.backup_dir/'train.py')]:
        for eval_amp in (True,False):
            origin=wrapper_transform_check(HERE/'train_truefp32.py',path,eval_amp)
            assert origin==('native' if label=='native' else 'wrapper')
            transformations[label+'_eval_amp_'+str(eval_amp)]=origin
    report['updated_launcher_transform_compatibility']=transformations
    report['max_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
    report['max_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
    report['notes']=['Four real validation sequences, one per regime, for prediction parity.',
        'Each graph case performs four real AdamW updates on in-memory models only; no checkpoint is saved.',
        'Hooks verify captured head/recurrent-linear output dtype; replays exercise first and continuing graphs.',
        'Losses are the real formula without torch.compile; CUDA Graph and fused AdamW are real.',
        'Launcher compatibility checks execute only its source transformation, not long training.',
        'This validates the AMP flag repair, not a leaderboard improvement.']

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backup-dir',type=Path,required=True,
        help='Mirrored pre-patch files: train.py, common.py and handoff/nov09_pipeline/{precision.py,train_truefp32.py}.')
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'runs/LE8T_s300.pt')
    ap.add_argument('--report',type=Path,default=HERE/'amp_fix_gpu_check.json')
    args=ap.parse_args()
    report=dict(status='running',started=datetime.now(timezone.utc).isoformat(),backup_dir=str(args.backup_dir))
    started=time.monotonic()
    try:
        run_checks(args,report);report['status']='passed'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc));raise
    finally:
        report['seconds']=time.monotonic()-started
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
