# Gen-7 valid teacher CT7XF (loaded by repro/jobs_students.py via runpy; globals FROM_LOG, SOUP, R, T, TCH, ENV, PY, REPO,
# JOBS_SO_FAR are injected). Rebuilds, as in the competition (other_session_shm/agy_day/build_gen7_teachers.py):
#   1. the 16 train-only Gen-2 "PROD_*" soups of run_prod_solo() (2 of them, PROD_SPC6/SPG6_hz_r3_soup3, are in jobs_students);
#      recipes: agy_v5/run_prod_main.sh (logs agy_v5/logs), agy_v5/run_prod_s2.sh, agy_day/run_main_q.sh + run_step4ab.sh
#      (logs agy_day/logs), agy_day/run_s2_q.sh (logs not archived -> command from the recipe);
#      Gen-2 teacher SPEC_PROD (agy_v5/run_prod_stage1_s2.sh OOF nets + agy_v5/make_prod_tch.py, build_tch_prod.log);
#   2. SOLO7 = 2-fold OOF blend of those soups + CT6F (build_gen7_teachers.py --part prod_solo);
#   3. the cross-fitted r3 nets XF_{RG,GLA,RGM}_r3_f{1,2} (teacher SOLO7; f1 = original log, --addvalid v1;
#      f2 = same command with --addvalid v2) and CT7XF (--part prod_xf).
# Train side of CT7XF = CT6 (symlink), as in the archive. Data subsets: agy_v5/agy_spec all_r{r}.npy == data/all_r{r}.npy
# (same sizes 1305/1257/3488/4557, "all train sequences of regime r").
import os
import subprocess

JOBS = []
V5, DAY = 'other_session_shm/agy_v5/logs', 'other_session_shm/agy_day/logs'
SPEC = f'{PY} -u agy_exp/train_wlob5_spec.py'
BUILD_ENV = 'PYTHONUNBUFFERED=1'
SPEC_PROD = f'{T}/train_tchSPEC_PROD.npy'
SOLO7 = f'{T}/train_tchSOLO7.npy'


def need_log(log):
    if not os.path.exists(f'{REPO}/{log}'):
        raise RuntimeError(f'missing original log {log}')
    return log


def from_log_t(name, log, teacher, init, subset, seed=None, vreg=None, deps=(), sets=()):
    """like FROM_LOG, for teachers that tch_of() does not know (SPEC_PROD, SOLO7): explicit teacher path."""
    lg = f'{REPO}/{need_log(log)}'
    s = [f'name={name}', f'outdir={R}', f'teacher={teacher}', f'init={R}/{init}.pt', f'subset={subset}'] + list(sets)
    if seed is not None:
        s.append(f'seed={seed}')
    p = subprocess.run([PY, f'{REPO}/repro/ns2cmd.py', lg, '/workspace/cx/agy_exp/train_wlob5_spec.py'] + sum([['--set', x] for x in s], []),
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'cannot rebuild {name} from {log}: {p.stderr}')
    env = ENV + (f' CX_VREG={vreg}' if vreg is not None else '')
    JOBS.append(dict(name=name, cmd=f'{env} {SPEC} {p.stdout.strip()}', done=f'{R}/{name}.pt', deps=list(deps), log=log))


def cmd_job(name, args, deps):
    JOBS.append(dict(name=name, cmd=f'{ENV} {SPEC} --name {name} --outdir {R} {args}', done=f'{R}/{name}.pt', deps=list(deps)))


def soup(name, parts):
    JOBS.append(dict(name=name, cmd=f'{PY} -u agy_exp/soup_wlob5.py {R}/{name}.pt ' + ' '.join(f'{R}/{p}.pt' for p in parts),
                     done=f'{R}/{name}.pt', deps=list(parts)))


# ---- extra base students needed as inits (original logs, teacher CT4)
FROM_LOG('PW5CT4_s96', need_log('cx/agy_exp/logs/PW5CT4_s96.log'))
FROM_LOG('PW5GCT4_s96', need_log('cx/agy_exp/logs/PW5GCT4_s96.log'))

# ---- sub-market clusters (cx/plots/markets_label.py), needed by the SPEC_PROD folds and by build_gen7_teachers;
#      lt_cluster_valid.npy must match the competition file (cx/handoff/literature_nov09/remote_setup/dataset_equivalence.json)
LTV_SHA = '4f9164756ebc7707fb2805baed85cb10e390c18e968d8e96d9b0e2691b41364e'
JOBS.append(dict(name='LT_CLUSTER', deps=[], done='/workspace/cx/data/lt_cluster_valid.npy',
                 cmd=f'{BUILD_ENV} {PY} -u plots/markets_label.py && (echo "{LTV_SHA}  data/lt_cluster_valid.npy" | sha256sum -c - '
                     f'|| {{ mv data/lt_cluster_valid.npy data/lt_cluster_valid.npy.BAD; exit 1; }})'))

# ---- Gen-2 teacher SPEC_PROD (agy_v5/run_prod_stage1_s2.sh verbatim, then make_prod_tch.py splits / build_tch)
JOBS.append(dict(name='SPEC_PROD_SPLITS', deps=['LT_CLUSTER'], done=f'{T}/all_r2_h1.npy',
                 cmd=f'{BUILD_ENV} {PY} -u {REPO}/repro/build_spec_prod.py splits'))
OOFC = ('--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 '
        '--kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 '
        f'--teacher {TCH["CT6"]} --evals 1')
OOF_JOBS = []
for h in (0, 1):
    for nm, cell, init, extra in (
            ('RG_r3', 'rglru-H192-k4-c1536-g80', 'PW5CT6_s96', f'--kd 15 --mirror "" --subset {T}/all_r3_h{h}.npy --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 96'),
            ('GLA_r3', 'gla-H6-k8-d32-c1536-g60', 'PW5GCT4_s197', f'--kd 15 --mirror "" --subset {T}/all_r3_h{h}.npy --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 197'),
            ('M_r2', 'rglru-H192-k4-c1536-g80', 'PW5CT4MF_s96', f'--kd 30 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset {T}/all_r2_h{h}.npy --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.15,0.85 --eval_reg 2 --seed 96')):
        n = f'PROD_OOF_{nm}_h{h}'
        OOF_JOBS.append(n)
        JOBS.append(dict(name=n, done=f'{R}/{n}.pt', deps=['SPEC_PROD_SPLITS', init],
                         cmd=f'{ENV} {SPEC} --name {n} --outdir {R} --cell {cell} {OOFC} --init {R}/{init}.pt {extra}'))
JOBS.append(dict(name='SPEC_PROD_TCH', deps=OOF_JOBS, done=f'{T}/valid_tchSPEC_PROD.npy',
                 cmd=f'{BUILD_ENV} {PY} -u {REPO}/repro/build_spec_prod.py build_tch --use_r2 1 --w15_r2 0.15 '
                     f'&& ln -sfn {T}/valid_tchCT6.npy {T}/valid_tchSPEC_PROD.npy'))   # as run_prod_stage1_s2.sh

SOUPS = ['PROD_SPC6_hz_r3_soup3', 'PROD_SPG6_hz_r3_soup3']      # defined in jobs_students.py


def gen2_from_logs(fam, logdir, seeds, init, reg, teacher=None):
    parts = []
    for s in seeds:
        n = f'{fam}_s{s}'
        lg = f'{logdir}/{n}.log'
        if teacher is None:
            FROM_LOG(n, need_log(lg), init=init, subset=f'data/all_r{reg}.npy', deps=[init])
        else:
            from_log_t(n, lg, teacher, init, f'data/all_r{reg}.npy', deps=[init, 'SPEC_PROD_TCH'])
        parts.append(n)
    soup(f'{fam}_soup3', parts)
    SOUPS.append(f'{fam}_soup3')


# ---- agy_v5/run_prod_main.sh (original logs; soups_prod_main.log: 3 nets each)
gen2_from_logs('PROD_C4_r0', V5, (96, 97, 98), 'PW5CT4_s96', 0)
gen2_from_logs('PROD_C4M_r1', V5, (96, 97, 98), 'PW5CT4MF_s96', 1)
gen2_from_logs('PROD_G2_GLA_r3', V5, (96, 197, 300), 'PW5GCT6_s197', 3, teacher=SPEC_PROD)
gen2_from_logs('PROD_G2_M_r2', V5, (96, 97, 98), 'PW5CT4MF_s96', 2, teacher=SPEC_PROD)
# ---- agy_day/run_main_q.sh wave C, run_step4ab.sh step 4B (original logs)
gen2_from_logs('PROD_C4s300_kd12_hz_r3', DAY, (96, 197, 300), 'PW5CT4_s300', 3)
gen2_from_logs('PROD_MC6_ct6_kd12_hz_r3', DAY, (96, 197, 300), 'PW5CT6_s96', 3)

# ---- agy_v5/run_prod_s2.sh (logs not archived: command from the recipe, verbatim)
V5C = ('--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hz 5 --hzt 4,16,64,256 --tdb 1.0 '
       '--kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --evals 1')
RG, RG60, GLA, GLA40 = 'rglru-H192-k4-c1536-g80', 'rglru-H192-k4-c1536-g60', 'gla-H6-k8-d32-c1536-g60', 'gla-H6-k8-d32-c1536-g40'
MIR = '--mirror exact --pmirror 0.5 --mirreg 1,2,3'
for fam, seeds, cell, reg, init, extra in (
        ('PROD_G1_M_r2', (96, 97, 98), RG, 2, 'PW5CT4MF_s96', f'{MIR} --hzg 1.0 --hzm 0.5 --kd 30 --epochs 2.5 --lr 2e-4 --w15 0.32,0.00,0.18,0.72'),
        ('PROD_C4u_r2', (96, 197, 300), RG60, 2, 'PW5CT4_s300', '--mirror "" --hzg 1.0 --hzm 0.5 --kd 30 --epochs 2.5 --lr 2e-4 --w15 0.35,0.00,0.18,0.68'),
        ('PROD_C4u_r1', (96, 197, 300), RG60, 1, 'PW5CT4_s300', '--mirror "" --hzg 1.0 --hzm 0.5 --kd 30 --epochs 3.0 --lr 2e-4 --w15 0.35,0.00,0.18,0.68'),
        ('PROD_C6_r0', (96, 97, 98), RG, 0, 'PW5CT6_s96', '--mirror "" --hzg 1.0 --hzm 0.5 --kd 30 --epochs 3.0 --lr 2e-4 --w15 0.32,0.00,0.18,0.72')):
    parts = [f'{fam}_s{s}' for s in seeds]
    for n, s in zip(parts, seeds):
        cmd_job(n, f'{V5C} --cell {cell} --subset data/all_r{reg}.npy --teacher {TCH["CT6"]} --init {R}/{init}.pt {extra} '
                   f'--eval_reg {reg} --seed {s}', deps=[init])
    soup(f'{fam}_soup3', parts)
    SOUPS.append(f'{fam}_soup3')

# ---- agy_day/run_s2_q.sh (teacher SPEC_PROD; logs not archived: command from the recipe, verbatim)
S2C = ('--odrop 0.03 --hz 5 --hzt 4,16,64,256 --hzg 2.0 --hzm 1.0 --ema 0.98 --epochs 4.0 --bs 16 --chunk 1000 --lr 0.0004 --wd 0.01 '
       '--addvalid "" --vrep 0 --kdreg 1.0,0.75,0.75,2.0 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --evals 1')
for fam, init, cell, extra in (
        ('PROD_G6_kd10_hz_r3', 'PW5GCT6_s197', GLA, '--kd 10.0'),
        ('PROD_G4s96_kd11_hz_r3', 'PW5GCT4_s96', GLA40, '--kd 11.0'),
        ('PROD_MC6_kd12_hz_r3', 'PW5CT6_s96', RG, f'{MIR} --kd 12.0'),
        ('PROD_G4s197_kd8_hz_r3', 'PW5GCT4_s197', GLA, '--kd 8.0')):
    parts = [f'{fam}_s{s}' for s in (96, 197, 300)]
    for n, s in zip(parts, (96, 197, 300)):
        cmd_job(n, f'--subset data/all_r3.npy --teacher {SPEC_PROD} --init {R}/{init}.pt --cell {cell} {extra} --seed {s} {S2C}',
                deps=[init, 'SPEC_PROD_TCH'])
    soup(f'{fam}_soup3', parts)
    SOUPS.append(f'{fam}_soup3')

assert len(SOUPS) == 16, SOUPS

# ---- SOLO7 (build_gen7_teachers.py --part prod_solo); train side of the Gen-7 teacher = CT6 (symlink, archive's best guess)
JOBS.append(dict(name='CT7_SOLO7', deps=SOUPS + ['LT_CLUSTER'], requires=[f'{T}/valid_tchCT6F.npy'], done=f'{T}/valid_tchSOLO7.npy',
                 cmd=f'ln -sfn {T}/train_tchCT6.npy {T}/train_tchCT7XF.npy && '
                     f'{BUILD_ENV} {PY} -u {REPO}/repro/build_ct7xf.py --part prod_solo --outdir {T}'))

# ---- XF7 cross-fitted r3 nets (teacher SOLO7, CX_VREG=3): f1 = original log (--addvalid v1), f2 = same with --addvalid v2
XF = {}
for nm, init in (('RG', 'PW5CT6_s96'), ('GLA', 'PW5GCT6_s197'), ('RGM', 'PW5CT4_s300')):
    for f, av in (('f1', 'v1'), ('f2', 'v2')):
        n = f'XF_{nm}_r3_{f}'
        from_log_t(n, f'{DAY}/XF_{nm}_r3_f1.log', SOLO7, init, 'data/all_r3.npy', vreg=3, deps=[init, 'CT7_SOLO7'], sets=[f'addvalid={av}'])
        XF[f'{nm.lower()}_{f}'] = n

# ---- CT7XF (build_gen7_teachers.py --part prod_xf)
JOBS.append(dict(name='CT7XF_TEACHER', deps=['CT7_SOLO7'] + list(XF.values()), done=f'{T}/valid_tchCT7XF.npy',
                 cmd=f'{BUILD_ENV} {PY} -u {REPO}/repro/build_ct7xf.py --part prod_xf --outdir {T} '
                     + ' '.join(f'--{k} {R}/{v}.pt' for k, v in XF.items())))

_clash = [j['name'] for j in JOBS if j['name'] in JOBS_SO_FAR]
if _clash:
    raise RuntimeError(f'jobs_ct7: job names already defined: {_clash}')
