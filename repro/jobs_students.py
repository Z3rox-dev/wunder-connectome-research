# Stages 3-5: students. Every training command is rebuilt verbatim from the `Namespace(...)` line of the ORIGINAL
# competition log of that run (repro/ns2cmd.py); only file locations are remapped:
#   teacher  -> rebuilt teachers in /dev/shm/repro_tch (stage 2); init -> runs_repro; subset -> data/all_r*.npy
# Teacher mapping (original -> reproduction):
#   CT6 -> CT6, CT4 -> CT4, CT4F -> CT4F, CT3F -> CT4F (CT3 generation not rebuilt),
#   CT7XF (Gen-7 teacher: train side = CT6, valid side = cross-fitted CT7XF) -> CT7XF rebuilt by repro/jobs_ct7.py
#   (train-only Gen-2 soups + cross-fitted r3 nets, other_session_shm/agy_day/build_gen7_teachers.py)
# Soup structure follows what was actually shipped (other_session_shm/agy_day/logs/prod2b_main*.status: several "soup3"
# files are in fact 2-seed soups).
import os
import subprocess

REPO = '/workspace/repo'
PY = '/venv/main/bin/python'
R = '/workspace/cx/runs_repro'
T = '/dev/shm/repro_tch'
ENV = 'OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=3 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1 PYTHONUNBUFFERED=1'
TCH = {'CT6': f'{T}/train_tchCT6.npy', 'CT4': f'{T}/train_tchCT4.npy', 'CT4F': f'{T}/train_tchCT4F.npy',
       'CT3F': f'{T}/train_tchCT4F.npy', 'CT7XF': f'{T}/train_tchCT7XF.npy'}
JOBS = []


def tch_of(path):
    b = os.path.basename(path)
    for k in ('CT7XF', 'CT6', 'CT4F', 'CT4', 'CT3F'):
        if f'train_tch{k}.npy' == b:
            return TCH[k]
    raise SystemExit(f'unknown teacher {path}')


def from_log(name, log, init=None, subset=None, seed=None, vreg=None, deps=()):
    """Job whose arguments are copied from the original log `log` (repo-relative)."""
    lg = f'{REPO}/{log}'
    ns = open(lg, errors='replace').read()
    teacher = ns.split("teacher='", 1)[1].split("'", 1)[0]
    sets = [f'name={name}', f'outdir={R}', f'teacher={tch_of(teacher)}']
    if init is not None: sets.append(f'init={R}/{init}.pt')
    if subset is not None: sets.append(f'subset={subset}')
    if seed is not None: sets.append(f'seed={seed}')
    for script in ('agy_exp/train_wlob5.py', 'agy_exp/train_wlob5_spec.py'):
        p = subprocess.run([PY, f'{REPO}/repro/ns2cmd.py', lg, f'/workspace/cx/{script}'] + sum([['--set', s] for s in sets], []),
                           capture_output=True, text=True)
        if p.returncode == 0:
            break
    else:
        raise SystemExit(f'cannot rebuild {name} from {log}: {p.stderr}')
    env = ENV + (f' CX_VREG={vreg}' if vreg is not None else '')
    JOBS.append(dict(name=name, cmd=f'{env} {PY} -u {script} {p.stdout.strip()}', done=f'{R}/{name}.pt', deps=list(deps), log=log))


def soup(name, parts):
    JOBS.append(dict(name=name, cmd=f'{PY} -u agy_exp/soup_wlob5.py {R}/{name}.pt ' + ' '.join(f'{R}/{p}.pt' for p in parts),
                     done=f'{R}/{name}.pt', deps=list(parts)))


AD = 'other_session_shm/agy_day/logs'
# ---- Stage 3: base students (teacher CT6 / CT4) and their F steps
from_log('PW5CT6_s96', 'r1_machine/cx/logs/PW5CT6_s96.log')
from_log('PW5GCT6_s197', 'r1_machine/cx/logs/PW5GCT6_s197.log')
from_log('PW5CT4_s300', 'cx/agy_exp/logs/PW5CT4_s300.log')
from_log('PW5GCT4_s197', 'cx/agy_exp/logs/PW5GCT4_s197.log')
from_log('PW5CT6M_s197', 'cx/agy_exp/logs/PW5CT6M_s197.log')
from_log('PW5CT6MF_s197', 'cx/agy_exp/logs/PW5CT6MF_s197.log', init='PW5CT6M_s197', deps=['PW5CT6M_s197'])
from_log('PW5CT4M_s96', 'cx/agy_exp/logs/PW5CT4M_s96.log')
from_log('PW5CT4MF_s96', 'cx/agy_exp/logs/PW5CT4MF_s96.log', init='PW5CT4M_s96', deps=['PW5CT4M_s96'])

# ---- Side-A minGRU pair (claude_tools/r1/fx_mact4.sh, verbatim; teacher CT4, F step with the cross-fitted valid teacher)
MAC = ('--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 '
       '--unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1')
MAENV = 'OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1 PYTHONUNBUFFERED=1'
for n, tick, nb, seed in (('MA15CT4', 3, 15, 96), ('MA25CT4', 1, 25, 197)):
    JOBS.append(dict(name=f'{n}_s{seed}', done=f'/workspace/cx/runs/{n}_s{seed}_last.pt', deps=[],
                     cmd=f'{MAENV} {PY} train.py --name {n}_s{seed} {MAC} --epochs 14 --lr 0.001 --addvalid all --vrep 3 '
                         f'--subset data/subset_all.npy --evals 2 --teacher {TCH["CT4"]} --tick {tick} --nb {nb} --seed {seed}'))
    JOBS.append(dict(name=f'{n}F_s{seed}', done=f'/workspace/cx/runs/{n}F_s{seed}.pt', deps=[f'{n}_s{seed}'],
                     cmd=f'{MAENV} {PY} train.py --name {n}F_s{seed} {MAC} --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 '
                         f'--seed 7 --teacher {TCH["CT4F"]} --tick {tick} --nb {nb} --init runs/{n}_s{seed}_last.pt'))

# ---- Stage 4: r3 "train-like" route = Gen-2 train-only specialists (other_session_shm/agy_v5/run_prod_s2.sh, verbatim)
SPC = (f'--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hz 5 --hzt 4,16,64,256 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 '
       f'--odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --evals 1 --outdir {R} '
       f'--subset data/all_r3.npy --teacher {TCH["CT6"]} --mirror "" --epochs 4.0 --lr 4e-4 --eval_reg 3')
for s in (96, 97, 98):
    JOBS.append(dict(name=f'PROD_SPC6_hz_r3_s{s}', done=f'{R}/PROD_SPC6_hz_r3_s{s}.pt', deps=['PW5CT6_s96'],
                     cmd=f'{ENV} {PY} -u agy_exp/train_wlob5_spec.py --name PROD_SPC6_hz_r3_s{s} {SPC} --cell rglru-H192-k4-c1536-g80 '
                         f'--init {R}/PW5CT6_s96.pt --hzg 2.5 --hzm 1.5 --kd 12 --w15 0.35,0.00,0.18,0.68 --seed {s}'))
for s, hzg, hzm, kd in ((96, 2.5, 1.5, 15), (197, 1.0, 0.5, 15), (300, 1.5, 1.0, 22)):
    JOBS.append(dict(name=f'PROD_SPG6_hz_r3_s{s}', done=f'{R}/PROD_SPG6_hz_r3_s{s}.pt', deps=['PW5GCT4_s197'],
                     cmd=f'{ENV} {PY} -u agy_exp/train_wlob5_spec.py --name PROD_SPG6_hz_r3_s{s} {SPC} --cell gla-H6-k8-d32-c1536-g60 '
                         f'--init {R}/PW5GCT4_s197.pt --hzg {hzg} --hzm {hzm} --kd {kd} --w15 0.32,0.00,0.18,0.72 --seed {s}'))
soup('PROD_SPC6_hz_r3_soup3', [f'PROD_SPC6_hz_r3_s{s}' for s in (96, 97, 98)])
soup('PROD_SPG6_hz_r3_soup3', [f'PROD_SPG6_hz_r3_s{s}' for s in (96, 197, 300)])

# ---- Stage 5: Gen-7 (other_session_shm/agy_day/prod2a_main.sh, prod2b_main.sh, prod2b_main_v2.sh, prod2b_s2.sh)
from_log('PROD7_F_C6_s96', f'{AD}/PROD7_F_C6_s96.log', init='PW5CT6_s96', deps=['PW5CT6_s96'])
from_log('PROD7_F_C4_s300', f'{AD}/PROD7_F_C4_s300.log', init='PW5CT4_s300', deps=['PW5CT4_s300'])
from_log('PROD7_F_G6_s197', f'{AD}/PROD7_F_G6_s197.log', init='PW5GCT6_s197', deps=['PW5GCT6_s197'])
from_log('PROD7_F_MC6_s197', f'{AD}/PROD7_F_MC6_s197.log', init='PW5CT6MF_s197', deps=['PW5CT6MF_s197'])
from_log('PROD7_F_MC4_s96', f'{AD}/PROD7_F_MC4_s96.log', init='PW5CT4MF_s96', deps=['PW5CT4MF_s96'])


def two_stage(fam, reg, f_init, seeds1, seeds2):
    """stage 1 (from the F-step net) -> soup -> stage 2 (from the stage-1 soup) -> soup; logs per seed when they exist."""
    def lg(stage, s):
        cand = [f'{AD}/PROD7_{fam}_r{reg}{stage}_s{s}.log'] + [f'{AD}/PROD7_{fam}_r{reg}{stage}_s{q}.log' for q in (96, 197, 300)]
        return next(c for c in cand if os.path.exists(f'{REPO}/{c}'))
    st1 = [f'PROD7_{fam}_r{reg}_st1_s{s}' for s in seeds1]
    for n, s in zip(st1, seeds1):
        from_log(n, lg('_st1', s), init=f_init, subset=f'data/all_r{reg}.npy', seed=s, vreg=reg, deps=[f_init])
    soup(f'PROD7_{fam}_r{reg}_st1_soup', st1)
    st2 = [f'PROD7_{fam}_r{reg}_s{s}' for s in seeds2]
    for n, s in zip(st2, seeds2):
        from_log(n, lg('', s), init=f'PROD7_{fam}_r{reg}_st1_soup', subset=f'data/all_r{reg}.npy', seed=s, vreg=reg,
                 deps=[f'PROD7_{fam}_r{reg}_st1_soup'])
    soup(f'PROD7_{fam}_r{reg}_soup3', st2)


two_stage('RG6', 3, 'PROD7_F_C6_s96', (96, 197, 300), (96, 197, 300))
two_stage('GLA6', 3, 'PROD7_F_G6_s197', (96, 197, 300), (96, 197))
two_stage('C6', 0, 'PROD7_F_C6_s96', (96, 197), (96, 197))
two_stage('MC4', 1, 'PROD7_F_MC4_s96', (96, 197), (96, 197))
two_stage('C4', 1, 'PROD7_F_C4_s300', (197, 300), (197, 300))
# r2: single stage, recipe from prod2b_s2.sh (its logs were not archived)
MC6 = (f'--outdir {R} --addvalid all --vrep 2 --vrep_scale 1 --bs 16 --chunk 1000 --wd 0.01 --hz 5 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 '
       f'--odrop 0.03 --ema 0.98 --teacher {TCH["CT7XF"]} --evals 1 --kd 60.0 --kdreg 1.0,1.0,1.0,1.5 --eval_reg 2 --epochs 3.5 --lr 0.00035 '
       f'--subset data/all_r2.npy --init {R}/PROD7_F_MC6_s197.pt --cell rglru-H192-k4-c1536-g80 --mirror exact --pmirror 0.5 --mirreg 1,2,3')
for s in (96, 197, 300):
    JOBS.append(dict(name=f'PROD7_MC6_r2_s{s}', done=f'{R}/PROD7_MC6_r2_s{s}.pt', deps=['PROD7_F_MC6_s197'],
                     cmd=f'{ENV} CX_VREG=2 {PY} -u agy_exp/train_wlob5_spec.py --name PROD7_MC6_r2_s{s} {MC6} --seed {s}'))
soup('PROD7_MC6_r2_soup3', [f'PROD7_MC6_r2_s{s}' for s in (96, 197, 300)])

# Gen-7 jobs wait for the Gen-7 valid teacher; the jobs that build it live in repro/jobs_ct7.py
CT7_READY = f'{T}/valid_tchCT7XF.npy'
for j in JOBS:
    if j['name'].startswith('PROD7_'):
        j.setdefault('requires', []).append(CT7_READY)
# jobs_ct7.py defines its jobs by calling FROM_LOG / SOUP (which append to JOBS here) or by returning extra job dicts
if os.path.exists(f'{REPO}/repro/jobs_ct7.py'):
    import runpy
    JOBS += runpy.run_path(f'{REPO}/repro/jobs_ct7.py', init_globals=dict(
        FROM_LOG=from_log, SOUP=soup, R=R, T=T, TCH=TCH, ENV=ENV, PY=PY, REPO=REPO, JOBS_SO_FAR=[j['name'] for j in JOBS])).get('JOBS', [])
