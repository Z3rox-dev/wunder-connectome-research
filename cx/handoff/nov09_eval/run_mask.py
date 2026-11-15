"""One GPU worker, four fixed seeds, optional finite wait on weight generation."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path('/workspace/cx')
HERE=Path(__file__).resolve().parent
PY='/venv/main/bin/python'
WEIGHTS=HERE/'train_pm_cyf.npy'
BASE=['--addvalid','v1','--vrep','0','--cell','mingru-H192','--layers','2',
      '--hid','192','--bs','16','--chunk','1000','--epochs','8','--kd','0',
      '--unmix','1','--sside','48','--hier','128','--lr','.001','--dist','1.0',
      '--fast','1','--graph','1','--maskw',str(WEIGHTS),'--evals','4']


def stamp(): return datetime.now(timezone.utc).isoformat()


def wait_generation(pid, start_ticks):
    started=time.monotonic()
    while not (WEIGHTS.exists() and Path(str(WEIGHTS)+'.json').exists()):
        proc=Path('/proc')/str(pid)
        if not proc.exists(): raise RuntimeError('Weight generation died before complete output')
        stat=(proc/'stat').read_text().split()
        if stat[2]=='Z' or (start_ticks and stat[21]!=str(start_ticks)):
            raise RuntimeError('Weight generation process ended or PID changed')
        log=HERE/'selection_generate.log'
        if time.monotonic()-started>10800 or (log.exists() and time.time()-log.stat().st_mtime>1200):
            raise RuntimeError('Weight generation exceeded 3h or progress stalled for 20min')
        time.sleep(10)
    import numpy as np
    p=np.load(WEIGHTS,mmap_mode='r')
    assert p.shape==(10607,20000) and p.dtype==np.float16
    assert np.isfinite(p[::53,::37]).all()
    meta=json.loads(Path(str(WEIGHTS)+'.json').read_text())
    assert meta['fit_seqs']=='valid V1 only' and meta['strength']==1.0
    print(stamp(),'WEIGHTS_READY',meta['old_mean'],meta['new_mean'],flush=True)


def train(seed):
    name=f'N9MASK_s{seed}'
    log=HERE/(name+'.log'); result=HERE/(name+'.status.json')
    if (ROOT/'runs'/f'{name}.pt').exists():
        raise RuntimeError('Refusing checkpoint overwrite '+name)
    env=os.environ.copy()
    env.update(TORCH_NT='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',
               CX_FASTSCAN='1',CX_NOPIN='1')
    # These tests use stock production arithmetic. Precision ablations belong to
    # the independent queue and must not contaminate this comparison.
    for key in ('CX_PRECISION_MODE','CX_EVAL_AMP','CX_EVAL_BS'):
        env.pop(key,None)
    cmd=[PY,str(ROOT/'train.py'),'--name',name,'--seed',str(seed)]+BASE
    state=dict(name=name,seed=seed,start=stamp(),command=cmd,state='running',log=str(log),
               weights_metadata=str(WEIGHTS)+'.json')
    started=time.monotonic()
    with log.open('w') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        state['pid']=proc.pid;result.write_text(json.dumps(state,indent=2)+'\n')
        print(stamp(),'START',name,'pid',proc.pid,flush=True)
        while proc.poll() is None:
            time.sleep(10)
            elapsed=time.monotonic()-started
            if elapsed>10800 or time.time()-log.stat().st_mtime>1200:
                state['failure']='runtime limit' if elapsed>10800 else 'log stalled for 20min'
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                break
        rc=proc.wait()
    text=log.read_text(errors='replace')
    success=rc==0 and 'DONE best v1' in text and (ROOT/'runs'/f'{name}_last.pt').exists()
    state.update(state='complete' if success else 'failed',exit_code=rc,end=stamp(),seconds=time.monotonic()-started)
    result.write_text(json.dumps(state,indent=2)+'\n')
    print(stamp(),'DONE' if success else 'FAIL',name,'seconds',round(state['seconds']),flush=True)
    if not success:raise RuntimeError(name+' failed; see '+str(log))
    return name


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--generation-pid',type=int,required=True)
    ap.add_argument('--generation-start-ticks',default='');args=ap.parse_args()
    try:
        wait_generation(args.generation_pid,args.generation_start_ticks)
        names=[train(seed) for seed in (300,400,500,600)]
        (HERE/'MASK_DONE.json').write_text(json.dumps(names,indent=2)+'\n')
        print(stamp(),'ALL_MASK_COMPLETE',flush=True)
    except BaseException as exc:
        (HERE/'MASK_FAIL.json').write_text(json.dumps({'time':stamp(),'error':repr(exc)},indent=2)+'\n')
        raise
