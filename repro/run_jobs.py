"""Minimal DAG runner: launches training jobs on N GPUs (K jobs per GPU), respecting dependencies, skipping finished ones.
A job = dict(name, cmd (list or str, run with bash), deps (names), gpu (optional), done (path that must exist at the end)).
usage: run_jobs.py JOBFILE.py [--ngpu 4] [--per_gpu 3]      JOBFILE defines JOBS = [...]"""
import argparse
import os
import runpy
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('jobfile'); ap.add_argument('--ngpu', type=int, default=4); ap.add_argument('--per_gpu', type=int, default=3)
ap.add_argument('--log', default='/workspace/repro/logs')
a = ap.parse_args()
def load_jobs():
    J = runpy.run_path(a.jobfile)['JOBS']
    n = [j['name'] for j in J]
    assert len(set(n)) == len(n), 'duplicate job names'
    return J


JOBS = load_jobs()
status = os.path.join(a.log, os.path.basename(a.jobfile).replace('.py', '.status'))
os.makedirs(a.log, exist_ok=True)


def is_done(j):
    return os.path.exists(j['done']) and os.path.getsize(j['done']) > 0


done = {j['name'] for j in JOBS if is_done(j)}
failed, running = set(), {}
load = [0] * a.ngpu
for n in sorted(done):
    print('SKIP', n, flush=True)
last_reload = time.time()
while len(done) + len(failed) < len(JOBS):
    if time.time() - last_reload > 120:      # the job file may grow while running (new jobs are appended)
        try:
            NEW = load_jobs(); known = {j['name'] for j in JOBS}
            for j in NEW:
                if j['name'] not in known:
                    JOBS.append(j); print('NEWJOB', j['name'], flush=True)
                    if is_done(j): done.add(j['name'])
        except Exception as e:
            print('reload failed:', e, flush=True)
        last_reload = time.time()
    for n, (p, g, j) in list(running.items()):
        if p.poll() is not None:
            load[g] -= 1; del running[n]
            ok = p.returncode == 0 and is_done(j)
            (done if ok else failed).add(n)
            msg = f'{"DONE" if ok else "FAIL"} {n} rc={p.returncode} {time.strftime("%FT%TZ", time.gmtime())}'
            print(msg, flush=True); open(status, 'a').write(msg + '\n')
    for j in JOBS:
        n = j['name']
        if n in done or n in failed or n in running:
            continue
        if any(d in failed for d in j.get('deps', [])):
            failed.add(n); msg = f'SKIPFAIL {n} (dependency failed)'; print(msg, flush=True); open(status, 'a').write(msg + '\n'); continue
        if not all(d in done for d in j.get('deps', [])):
            continue
        if not all(os.path.exists(f) for f in j.get('requires', [])):      # wait for files produced outside this runner
            continue
        g = j.get('gpu', min(range(a.ngpu), key=lambda q: load[q]))
        if load[g] >= a.per_gpu:
            continue
        cmd = j['cmd'] if isinstance(j['cmd'], str) else ' '.join(j['cmd'])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), **{k: str(v) for k, v in j.get('env', {}).items()})
        lf = open(os.path.join(a.log, n + '.log'), 'w')
        running[n] = (subprocess.Popen(['bash', '-c', cmd], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd='/workspace/cx'), g, j)
        load[g] += 1
        msg = f'START {n} gpu{g} {time.strftime("%FT%TZ", time.gmtime())}'; print(msg, flush=True); open(status, 'a').write(msg + '\n')
        time.sleep(15)      # stagger start-up (data loading / CUDA graph capture)
    time.sleep(10)
print('ALL_END done', len(done), 'failed', len(failed), sorted(failed), flush=True)
open(status, 'a').write(f'ALL_END failed={sorted(failed)}\n')
sys.exit(1 if failed else 0)
