"""Two supervised workers; bounded runtime, stall guard, immutable source check."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
PY = '/venv/main/bin/python'
BASE = ['--addvalid','v1','--vrep','0','--cell','mingru-H192','--layers','2',
        '--hid','192','--bs','16','--chunk','1000','--epochs','8','--kd','0',
        '--unmix','1','--sside','48','--hier','128','--lr','0.001','--dist','1.0',
        '--fast','1','--graph','1','--maskw','data/train_pm.npy','--evals','4',
        '--odrop','0.1','--amp','1']
FILES = [ROOT/'common.py',ROOT/'train.py',HERE/'method.py',HERE/'train_rdrop.py']
STOP = threading.Event()

def hashes():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}

def stamp():
    return datetime.now(timezone.utc).isoformat()

def run(alpha, seed, expected):
    if STOP.is_set(): raise RuntimeError('Another lane failed; queue paused.')
    assert hashes() == expected, 'Source changed after protocol lock.'
    name = f'LITRD{alpha}_s{seed}'
    result = HERE/'results'/f'{name}.status.json'
    logfile = HERE/'logs'/f'{name}.log'
    assert not (ROOT/'runs'/f'{name}.pt').exists() and not result.exists(), name
    env = os.environ.copy()
    env.update(CX_RD_ALPHA=str(alpha), CX_EVAL_BS='16', TORCH_NT='2',
        OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2',
        CX_FASTSCAN='1', CX_NOPIN='1')
    cmd = [PY,str(HERE/'train_rdrop.py'),'--name',name,'--seed',str(seed)] + BASE
    started = time.monotonic()
    status = dict(name=name,alpha=alpha,seed=seed,start=stamp(),state='running',
        command=cmd,source_hashes=expected,log=str(logfile))
    with logfile.open('w') as out:
        proc = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        status['pid'] = proc.pid
        result.write_text(json.dumps(status,indent=2)+'\n')
        print(stamp(),'START',name,'pid',proc.pid,flush=True)
        while proc.poll() is None:
            time.sleep(10)
            elapsed = time.monotonic()-started
            if elapsed > 14400 or time.time()-logfile.stat().st_mtime > 1200:
                status['failure'] = 'runtime limit' if elapsed > 14400 else 'stalled log'
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
                break
        rc = proc.wait()
    success = rc == 0 and 'DONE best v1' in logfile.read_text(errors='replace')
    success = success and (ROOT/'runs'/f'{name}_last.pt').exists()
    status.update(state='complete' if success else 'failed',exit_code=rc,end=stamp(),
        seconds=time.monotonic()-started)
    result.write_text(json.dumps(status,indent=2)+'\n')
    print(stamp(),status['state'],name,round(status['seconds']),flush=True)
    if not success:
        STOP.set()
        raise RuntimeError(f'{name} failed. Inspect {logfile}.')
    return name

def lane(alpha, expected):
    return [run(alpha,s,expected) for s in (300,400,500,600)]

if __name__ == '__main__':
    for p in ('logs','results'): (HERE/p).mkdir(exist_ok=True)
    manifest = HERE/'results/launch_manifest.json'
    assert not manifest.exists(), 'Do not overwrite a previous run.'
    expected = hashes()
    manifest.write_text(json.dumps(dict(start=stamp(),source_hashes=expected,
        workers=2,seeds=[300,400,500,600],alpha=[0,1],base=BASE),indent=2)+'\n')
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(lane,a,expected) for a in (0,1)]
        done = [j.result() for j in jobs]
    (HERE/'results/DONE.json').write_text(json.dumps(dict(end=stamp(),models=done),indent=2)+'\n')
    print(stamp(),'ALL_COMPLETE',flush=True)
