# Stage 1: label-only teacher members (kd 0). Recipes copied from the competition launchers:
#   WorldLOB4 : r1_machine/cx/wl4m.sh                 (logs r1_machine/cx/logs/WL4P_s*.log)
#   WorldLOB5 : r1_machine/cx/w5m.sh                  (logs r1_machine/cx/logs/WL5P_s*.log)
#   WL5 GLA   : cx/agy_exp/run_s2_ct3_and_h0.sh       (log  cx/agy_exp/logs/WL5GP_s197.log)
# P = train(all) + valid(all) x3 ; V1 = train(all) + V1 x3 (honest on V2) ; V2 = train(all) + V2 x3 (honest on V1)
PY = '/venv/main/bin/python'
OUTP = '/workspace/cx/runs_p'
ENV = 'OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=3 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1'
M4 = f'--um_var 3 --hzt 4,16,64,256 --epochs 7.0 --mirror exact --mirreg 1,2,3 --evals 1 --save_all_evals 0 --subset data/subset_all.npy --vrep 3 --outdir {OUTP}'
M5 = f'--um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --subset data/subset_all.npy --vrep 3 --outdir {OUTP}'
G5 = f'--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 {M5}'
GAMMA = {96: 'g40', 197: 'g60', 300: 'g80'}
AV = {'P': 'all', 'V1': 'v1', 'V2': 'v2'}
JOBS = []


def add(name, script, args):
    JOBS.append(dict(name=name, cmd=f'{ENV} {PY} {script} --name {name} {args}', done=f'{OUTP}/{name}.pt'))


for s in (96, 197, 300):
    add(f'WL4P_s{s}', '-m agy_exp.train_wlob4', f'--cell rglru-H192-k4-c1536-{GAMMA[s]} {M4} --addvalid all --seed {s}')
for v in ('V1', 'V2'):
    add(f'WL4{v}_s96', '-m agy_exp.train_wlob4', f'--cell rglru-H192-k4-c1536-g40 {M4} --addvalid {AV[v]} --seed 96')
for s in (96, 197):
    for v in ('P', 'V1', 'V2'):
        add(f'WL5{v}_s{s}', '-u agy_exp/train_wlob5.py', f'--cell rglru-H192-k4-c1536-{GAMMA[s]} {M5} --addvalid {AV[v]} --seed {s}')
        add(f'WL5G{v}_s{s}', '-u agy_exp/train_wlob5.py', f'--cell gla-H6-k8-d32-c1536-{GAMMA[s]} {G5} --addvalid {AV[v]} --seed {s}')
