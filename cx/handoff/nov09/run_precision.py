"""Bounded two-worker research queue, managed by supervisor; never stops Vast."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/workspace/cx')
HERE = ROOT / 'handoff/nov09'
PY = '/venv/main/bin/python'
BASE = ['--addvalid','v1','--vrep','0','--cell','mingru-H192','--layers','2',
        '--hid','192','--bs','16','--chunk','1000','--epochs','8','--kd','0',
        '--unmix','1','--sside','48','--hier','128','--lr','0.001','--dist','1.0',
        '--fast','1','--graph','1','--maskw','data/train_pm.npy','--evals','4']

def stamp():
    return datetime.now(timezone.utc).isoformat()

def run(mode, seed):
    name = f'N9{"FP" if mode == "full" else "UM"}_s{seed}'
    log = HERE / 'logs' / (name + '.log')
    result = HERE / 'results' / (name + '.status.json')
    env = os.environ.copy()
    env.update(CX_PRECISION_MODE=mode, CX_EVAL_AMP='0' if mode=='full' else '1',
               CX_EVAL_BS='16', TORCH_NT='2', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2',
               CX_FASTSCAN='1', CX_NOPIN='1')
    cmd = [PY, str(ROOT/'handoff/nov09_pipeline/train_truefp32.py'), '--name',name,
           '--seed',str(seed), '--amp','0' if mode=='full' else '1'] + BASE
    if (ROOT/'runs'/f'{name}.pt').exists():
        raise RuntimeError(f'Refusing overwrite of existing checkpoint {name}')
    started = time.monotonic()
    state = dict(name=name, mode=mode, seed=seed, start=stamp(), command=cmd,
                 state='running', log=str(log))
    with log.open('w') as f:
        proc = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        state['pid'] = proc.pid
        result.write_text(json.dumps(state,indent=2)+'\n')
        print(stamp(), 'START',name,'pid',proc.pid,flush=True)
        while proc.poll() is None:
            time.sleep(10)
            elapsed = time.monotonic()-started
            if elapsed > 10800 or time.time()-log.stat().st_mtime > 1200:
                state['failure']='runtime limit' if elapsed > 10800 else 'log stalled for 20 min'
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
                break
        rc = proc.wait()
    text = log.read_text(errors='replace')
    success = rc==0 and 'DONE best v1' in text and (ROOT/'runs'/f'{name}_last.pt').exists()
    state.update(state='complete' if success else 'failed',exit_code=rc,end=stamp(),seconds=time.monotonic()-started)
    result.write_text(json.dumps(state,indent=2)+'\n')
    print(stamp(),'DONE' if success else 'FAIL',name,'seconds',round(state['seconds']),flush=True)
    if not success:
        raise RuntimeError(f'{name} failed; see {log}')
    return name

def lane(mode):
    names=[]
    for seed in (300,400,500,600):
        names.append(run(mode,seed))
    return names

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(lane,mode) for mode in ('full','frontend')]
        completed=[f.result() for f in futures]
    (HERE/'results/PRECISION_DONE.json').write_text(json.dumps(completed,indent=2)+'\n')
    print(stamp(),'ALL_PRECISION_COMPLETE',flush=True)
