"""Optuna search over the training hyper-parameters of the delivered recipe (GRU 1x128, distilled from teacher3, 4 epochs).
Objective = final V1 score (selection half); V2 (clean half) is stored but never optimised.  usage: python search.py <n_trials>"""
import sys, os, re, json, subprocess, optuna
CX = '/workspace/cx'; DB = f'sqlite:///{CX}/optuna/study.db'
def objective(t):
    p = dict(lr=t.suggest_float('lr', 5e-4, 6e-3, log=True), wd=t.suggest_float('wd', 1e-3, 0.2, log=True),
             bs=t.suggest_categorical('bs', [16, 32, 64]), chunk=t.suggest_categorical('chunk', [1000, 2000, 4000]),
             mse=t.suggest_float('mse', 0.0, 0.4), kd=t.suggest_float('kd', 8, 120, log=True), dist=t.suggest_float('dist', 0.2, 4, log=True),
             maskfloor=t.suggest_float('maskfloor', 0.02, 0.5, log=True), b2=t.suggest_categorical('b2', [0.99, 0.999]), drop=0.0)
    name = f'OPT{t.number:03d}'; log = f'{CX}/logs/{name}.log'
    cmd = ['python', 'train.py', '--name', name, '--layers', '1', '--hid', '128', '--seed', '1', '--epochs', '4', '--maskw', 'data/train_pm.npy',
           '--teacher', 'data/train_tch3.npy'] + sum([[f'--{k}', str(v)] for k, v in p.items() if k != 'drop'], [])
    with open(log, 'w') as f: r = subprocess.run(cmd, cwd=CX, stdout=f, stderr=subprocess.STDOUT)
    ev = [json.loads(s[5:]) for s in open(log) if s.startswith('EVAL ')]
    for q in (f'{CX}/runs/{name}.pt', f'{CX}/runs/{name}_last.pt'):          # keep disk free; configs are reproducible from the study
        if os.path.exists(q): os.remove(q)
    if r.returncode != 0 or not ev: raise optuna.TrialPruned()
    t.set_user_attr('v2', ev[-1]['v2']); t.set_user_attr('best_v1', max(e['v1'] for e in ev))
    return ev[-1]['v1']
study = optuna.create_study(study_name='gru_kd', storage=DB, direction='maximize', load_if_exists=True, sampler=optuna.samplers.TPESampler(n_startup_trials=12, seed=int.from_bytes(os.urandom(2), 'big')))
if len(study.trials) == 0:                                                   # trial 0 = the current recipe, as reference
    study.enqueue_trial(dict(lr=2e-3, wd=1e-2, bs=32, chunk=2000, mse=0.1, kd=30.0, dist=1.0, maskfloor=0.1, b2=0.999))
study.optimize(objective, n_trials=int(sys.argv[1]))
