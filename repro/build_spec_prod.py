"""Gen-2 train teacher SPEC_PROD (teacher of PROD_G2_* and of the s2 PROD_*_hz_r3 soups): runs
other_session_shm/agy_v5/make_prod_tch.py UNCHANGED except for file locations
(all_r{2,3} -> data/, train_tchCT6 / folds / output -> /dev/shm/repro_tch, OOF nets -> runs_repro).
usage: build_spec_prod.py splits | build_tch --use_r2 1 --w15_r2 0.15   (arguments of the original run, build_tch_prod.log)"""
import sys

REPO = '/workspace/repo'
R = '/workspace/cx/runs_repro'
T = '/dev/shm/repro_tch'
SRC = f'{REPO}/other_session_shm/agy_v5/make_prod_tch.py'
src = open(SRC).read()
for old, new in ((f"sys.path.insert(0, '/dev/shm/agy_v5')", f"sys.path.insert(0, '{REPO}/other_session_shm/agy_v5')"),
                 ("SRC_TCH = '/dev/shm/agy_spec/tch'", f"SRC_TCH = '{T}'"),
                 ("TCH_DIR = '/dev/shm/agy_v5/tch'", f"TCH_DIR = '{T}'"),
                 ("PROD_RUNS = '/dev/shm/agy_v5/prod_runs'", f"PROD_RUNS = '{R}'"),
                 ("f'{SRC_TCH}/all_r3.npy'", "'/workspace/cx/data/all_r3.npy'"),
                 ("f'{SRC_TCH}/all_r2.npy'", "'/workspace/cx/data/all_r2.npy'")):
    if src.count(old) != 1:
        raise RuntimeError(f'pattern count != 1: {old}')
    src = src.replace(old, new)
print('build_spec_prod: running', SRC, 'with redirected paths; args', sys.argv[1:], flush=True)
sys.argv = [SRC] + sys.argv[1:]
exec(compile(src, SRC, 'exec'), {'__name__': '__main__', '__file__': SRC})
