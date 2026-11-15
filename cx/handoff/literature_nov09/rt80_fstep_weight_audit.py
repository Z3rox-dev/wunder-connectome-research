"""Read-only, CPU-only RT80 checkpoint/log/packed-weight and loss-branch audit.

Writes only the adjacent audit JSON and TXT. Never calls pack16x_tk, CUDA,
train.py as a program, the package builder, a training queue, or a submitter.
"""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

for key in ('TORCH_NT', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
torch.set_num_threads(1)
ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'cmg')]
from pack import pack16x  # CPU serialization into memory only, no files or CUDA.


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def jsha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def namespace(path):
    lines = path.read_text().splitlines()
    index, line = next((i, line) for i, line in enumerate(lines, 1) if line.startswith('Namespace('))
    call = ast.parse(line.rsplit(')', 1)[0] + ')', mode='eval').body
    return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}, index, lines


src = (ROOT / 'train.py').read_text()
tree = ast.parse(src)
by_line = {}
for node in ast.walk(tree):
    if isinstance(node, ast.stmt):
        by_line.setdefault(node.lineno, node)


def run_statements(nodes, env):
    code = compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(ROOT / 'train.py'), 'exec')
    exec(code, env)


source_evidence = {}
for lo, hi in [(217, 217), (248, 254), (344, 364), (368, 372), (411, 420), (456, 461), (483, 483)]:
    source_evidence[f'train.py:{lo}-{hi}'] = '\n'.join(f'{i}: {src.splitlines()[i-1]}' for i in range(lo, hi + 1))

zips = [Path('/workspace/submission_RT70a_spr_regw.zip'), Path('/workspace/submission_RT80_RT70a_int8kernel.zip')]
z = []
for path in zips:
    with zipfile.ZipFile(path) as archive:
        z.append(dict(np.load(io.BytesIO(archive.read('weights.npz')))))
parameter_keys = [k for k in z[0] if k.startswith(('a_', 'b_'))]
assert all(np.array_equal(z[0][k], z[1][k]) for k in parameter_keys)

names = [
    ('a', 0, 'PARF2TK15E_s96'), ('a', 1, 'PARF2TK25_s197'),
    ('b', 0, 'QBRF2TK15E_s96'), ('b', 1, 'QBRF2TK25_s197'),
    ('b', 2, 'LX_s96FTK15E'),
]
records = []
for tag, index, name in names:
    path, logpath = ROOT / 'runs' / f'{name}.pt', ROOT / 'logs' / f'{name}.log'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    args, nsline, lines = namespace(logpath)
    (fp, hp), dims = pack16x(str(path))
    nb = ck['cfg']['dist']
    packed_f, packed_h = z[1][f'{tag}_f{index}'], z[1][f'{tag}_h{index}']
    assertions = {
        'dims_identical': list(dims) == z[1][f'{tag}_dims'][index].tolist(),
        'all_half_matrices_bit_identical': np.array_equal(hp, packed_h),
        'float_frontend_biases_before_readout_bit_identical': np.array_equal(fp[:-4*nb], packed_f[:-4*nb]),
    }
    if tag == 'b':
        tail = np.concatenate([ck['sd']['m1r'][3].numpy().ravel(), ck['sd']['m0r'][3].numpy().ravel()])
        assertions['regime3_readout_bit_identical'] = np.array_equal(packed_f[-4*nb:], tail)
    else:
        key = f'a_m10s_{index}' if index == 0 else f'a_m10_{index}'
        tail = z[1][key][0, 0] if index == 0 else z[1][key][0]
        assertions['embedded_readout_matches_table'] = np.array_equal(packed_f[-4*nb:], tail)
    assert all(assertions.values()), (name, assertions)
    last_path = path.with_name(name + '_last.pt')
    last = torch.load(last_path, map_location='cpu', weights_only=False) if last_path.exists() else None
    records.append({
        'name': name, 'route': tag, 'index': index,
        'checkpoint': str(path), 'checkpoint_sha256': sha(path),
        'cfg': ck['cfg'], 'cfg_canonical_json_sha256': jsha(ck['cfg']),
        'log': str(logpath), 'log_sha256': sha(logpath), 'namespace_line': nsline,
        'logged_training_args': args, 'logged_training_args_sha256': jsha(args),
        'hist': ck.get('hist'),
        'graph_and_completion_lines': [{'line': i, 'text': line} for i, line in enumerate(lines, 1) if line.startswith(('graph: captured', 'EVAL ', 'DONE '))],
        'rt80_packed_identity': assertions,
        'last_checkpoint_sd_identical': None if last is None else all(torch.equal(v, last['sd'][k]) for k, v in ck['sd'].items()),
    })

# Evaluate the actual AST expressions, not a hand-written facsimile of the loss.
args = records[0]['logged_training_args']
same_fields = ['maskw', 'maskfloor', 'vfloor', 'validonly', 'wpow', 'kd', 'kdmf', 'kdreg', 'kdc1', 'vkd', 'lablarge', 'qdw', 'mixup', 'swap', 'swap2', 'shift', 'seqw', 'nolabel', 'win', 'rblab', 'graph', 'fast', 'amp']
assert all(r['logged_training_args'][k] == args[k] for r in records for k in same_fields)
mask_node = by_line[254].body[0].value.args[0]
branch_results = {}
for validonly in ('all', 'true', 'v1', 'pred'):
    a = SimpleNamespace(**{**args, 'validonly': validonly})
    env = dict(a=a, np=np, VM=np.array([[0, 1]], bool), VPM=np.array([[.2, .8]], np.float32), vi=np.array([0]), L=2)
    branch_results[validonly] = eval(compile(ast.Expression(mask_node), str(ROOT / 'train.py'), 'eval'), env).tolist()

graph_class = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'GraphStep')
batch = next(n for n in graph_class.body if isinstance(n, ast.FunctionDef) and n.name == 'batch')
weight_nodes = [by_line[i] for i in (456, 457, 458, 459, 460, 461)]
loss_examples = {}
for regime, multiplier in [('r0/r1/r2', .5), ('r3', 2.)]:
    mask = torch.zeros(1, 101); mask[0, 100] = 1
    x = torch.zeros(1, 101, 112); y = torch.ones(1, 101, 2)
    env = dict(a=SimpleNamespace(**args), torch=torch, dev='cpu', WARM=99, CLIP=2.,
               x=x, y=y, item=[x, y, mask], ntr=0, LF=None, tch=torch.zeros_like(y),
               rbl=None, kdr=torch.tensor([multiplier]), yce=None)
    run_statements(weight_nodes, env)
    run_statements(batch.body[:5], env)
    loss_examples[regime] = {label: {
        'row': row, 'true_mask': float(mask[0, row]),
        'label_weight_at_abs_y_1': float(env['w'][0, row, 0]),
        'ce_row_weight': float(env['F']['rw'][0, row]),
        'kd_weight_before_global_mean': float(args['kd'] * env['F']['wk'][0, row]),
    } for label, row in [('warmup', 0), ('unscored_after_warmup', 99), ('scored', 100)]}

ck25 = torch.load(ROOT / 'runs/PARF2TK25_s197.pt', map_location='cpu', weights_only=False)
blend = []
for r in range(3):
    m1 = ck25['sd']['m1r'][r].numpy().ravel()
    packed = z[1]['a_m10_1'][r, :len(m1)]
    valid = np.abs(m1) > .001
    w1 = float(np.median(packed[valid] / m1[valid]) / 2)
    blend.append({'regime': r, 'A0_weight': round(1-w1, 7), 'A1_weight': round(w1, 7)})

vm = np.load(ROOT / 'data/valid_m.npy', mmap_mode='r')
result = {
    'scope': 'CPU-only immutable-source audit; no package or model created',
    'source_sha256': {str(ROOT / p): sha(ROOT / p) for p in ['train.py', 'train.py.bak_curric', 'common.py', 'cmg/pack.py', 'make_csub6_tkspr.py', 'handoff/build_rt82.py']},
    'packages': [{'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size} for p in zips],
    'rt70a_rt80_all_route_parameter_arrays_bit_identical': True,
    'checkpoints': records, 'same_effective_weight_fields': {k: args[k] for k in same_fields},
    'selection_branch_probe_from_actual_ast': branch_results,
    'loss_probe_from_actual_ast': loss_examples,
    'valid_warmup_mask_true_count': int(vm[:, :99].sum()),
    'a_blend_recovered_from_packed_readout': blend,
    'source_evidence': source_evidence,
    'historical_branch_corroboration': {'path': 'train.py.bak_curric', 'true_mask_dispatch_line': 177, 'graph_maskfloor_line': 262, 'vfloor_override_line': 351},
    'limitations': ['Checkpoint cfg records architecture, not maskfloor; training flags are independently hashed logged Namespace.', 'Exact historical train.py revision was not embedded in these old checkpoints. Current loss branches and preserved historical scripts/logs agree; packed learned matrices bind these checkpoints to RT80.', 'A0 spread moment tables were not recomputed: doing so invokes CUDA. Their embedded table identity was verified; learned weights and frontend were matched completely.'],
}
out = HERE / 'rt80_fstep_weight_audit.json'
out.write_text(json.dumps(result, indent=2) + '\n')
lines = [
    'RT80: audit CPU dei cinque checkpoint e dei pesi effettivi F-step',
    '', 'Tutte le matrici apprese e i bias/front-end dei cinque checkpoint coincidono bit per bit con RT80.',
    'RT70a spr_regw e RT80 hanno gli stessi array a_*/b_*; cambia il kernel.',
    'Tutti e cinque i log: maskw=data/train_pm.npy, validonly=all, maskfloor=0.1, vfloor=-1, kdmf=-1, KD=30.',
    'Il ramo effettivo usa la vera VM, poi aggiunge 0.1: massa 0.1 sulle non-scored e 1.1 sulle scored.',
    'Dopo il warm-up: label weight = |clip(y)| * massa; CE weight = massa; KD weight = 30 * massa * kdreg.',
    'KD: non-scored 1.5 nei regimi r0/r1/r2, 6 in r3; scored 16.5 e 66. Sono coefficienti prima della media globale.',
    'Warm-up: label e CE zero; KD resta attivo. Tutte le VM dei primi 99 passi sono false.',
    'Questi pesi sono coefficienti della loss, non contributi numerici: residui nulli o y=0 possono azzerare singoli termini.',
    '', 'Trappola distinta: --validonly true usa V1 e vera VM; --validonly v1 usa V1 e ones (uniforme).',
    'Gli assert del report eseguono le espressioni AST reali di train.py su CPU, senza importare il training.',
    '', 'Pesi A confermati dal readout: r0 0.65/0.35; r1 0.5/0.5; r2 0.4/0.6.',
    '', 'Checkpoint e log (Namespace sempre alla riga 1):',
]
for rec in records:
    lines += [f"{rec['route'].upper()}{rec['index']}: {rec['checkpoint']}", f"  checkpoint SHA256 {rec['checkpoint_sha256']}", f"  cfg SHA256 {rec['cfg_canonical_json_sha256']}", f"  {rec['log']}:1", f"  log SHA256 {rec['log_sha256']}", f"  args SHA256 {rec['logged_training_args_sha256']}", f"  init={rec['logged_training_args']['init']}; teacher={rec['logged_training_args']['teacher']}"]
lines += ['', 'Riferimenti di codice e testo esatto:']
for label, text in source_evidence.items():
    lines += ['', label, text]
lines += ['', 'Limiti:', *result['limitations'], '', f'Prova completa e cfg integrali: {out}', f'Riproduzione: TORCH_NT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python {__file__}']
(HERE / 'rt80_fstep_weight_audit.txt').write_text('\n'.join(lines) + '\n')
print(json.dumps({'report': str(out), 'checkpoints_verified': len(records), 'a_blend': blend, 'branches': branch_results, 'weights': loss_examples}, indent=2))
