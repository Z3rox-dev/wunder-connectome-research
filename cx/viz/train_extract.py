"""Training-side data for the observatory page: loss/LR/eval curves from logs, weight evolution from the snapshots
copied by viz/snapwatch.sh (+ the reconstructed initial weights), project history of public scores.
usage: python viz/train_extract.py <out dir> <film run> <run> [<run> ...]"""
import sys, os, re, json, glob, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); from common import *
OUT, FILM, RUNS = sys.argv[1], sys.argv[2], sys.argv[3:]
out = dict(runs=[])
for n in RUNS:
    f = f'/workspace/cx/logs/{n}.log'
    if not os.path.exists(f): continue
    txt = open(f).read()
    loss = [[int(b), float(l), float(lr)] for b, nb, l, lr in re.findall(r'^b (\d+)/(\d+) loss ([\d.]+) lr ([\d.e+-]+)', txt, re.M)]
    nb = re.search(r'^b \d+/(\d+)', txt, re.M); nb = int(nb.group(1)) if nb else 0
    ev = [json.loads(l[5:]) for l in txt.splitlines() if l.startswith('EVAL {')]
    args = re.search(r"^Namespace\((.*)\)", txt, re.M); args = args.group(1) if args else ''
    def pick(k):
        m = re.search(rf"\b{k}=('([^']*)'|[^,]+)", args)
        return '' if not m else (m.group(2) if m.group(2) is not None else m.group(1))
    out['runs'].append(dict(name=n, nb=nb, done=len(loss) and loss[-1][0] >= nb - 20, loss=loss[::2],
                            evals=[dict(b=e['b'], v1=round(e['v1'], 5), v2=round(e['v2'], 5), t=round(e['t'])) for e in ev],
                            args=dict(addvalid=pick('addvalid'), sx=pick('sx'), kdreg=pick('kdreg'), kd=pick('kd'), epochs=pick('epochs'), hid=pick('hid'), layers=pick('layers'))))

# ---------------------------------------------------------------- weight film
snaps = sorted(glob.glob(f'/workspace/cx/viz/snaps/{FILM}/*.pt'), key=lambda p: int(os.path.basename(p)[:-3]))
cks = [torch.load(p, weights_only=False, map_location='cpu') for p in snaps]
fin = cks[-1]
torch.manual_seed(int(re.search(r'_s(\d+)', FILM).group(1)))      # train.py seeds just before Net(): same seed -> same initial weights
init = Net(fin['dscale'], **fin['cfg']).state_dict()
frames = [('nascita', 0, {k: v.float() for k, v in init.items()}, None)] + [(f'b{c["hist"][-1]["b"]}', c['hist'][-1]['b'] + 1, {k: v.float() for k, v in c['sd'].items()}, c['hist'][-1]) for c in cks]
KEYS = ['sside_lin.weight', 'hier_lin.weight', 'sx_proj.weight', 'rnn.inp.weight', 'rnn.cells.0.lin.weight', 'rnn.cells.0.out.weight', 'rnn.mlps.0.0.weight',
        'rnn.cells.1.lin.weight', 'rnn.cells.1.out.weight', 'rnn.mlps.1.0.weight', 'head.weight']
KEYS = [k for k in KEYS if k in init]
SHOW = ['hier_lin.weight', 'rnn.cells.0.lin.weight', 'head.weight']
mx = {k: float(frames[-1][2][k].abs().max()) for k in SHOW}
film = dict(run=FILM, keys=KEYS, show=[dict(k=k, shape=list(init[k].shape), max=mx[k]) for k in SHOW], frames=[])
blob = []
prev = None
for lab, b, sd, h in frames:
    fr = dict(label=lab, b=b, v1=round(h['v1'], 5) if h else None, v2=round(h['v2'], 5) if h else None,
              norm={k: round(float(sd[k].norm()), 4) for k in KEYS},
              dprev={k: (round(float((sd[k] - prev[k]).norm() / (prev[k].norm() + 1e-9)), 5) if prev else None) for k in KEYS},
              dfin={k: round(float((sd[k] - frames[-1][2][k]).norm() / (frames[-1][2][k].norm() + 1e-9)), 5) for k in KEYS},
              # memory of each layer-1/2 unit implied by the gate bias alone (sigmoid(bias) = share rewritten per row with zero input)
              gate_bias=[np.round(sd[f'rnn.cells.{i}.lin.bias'][:sd[f'rnn.cells.{i}.lin.bias'].shape[0] // 2].numpy(), 3).tolist() for i in range(2)])
    for k in SHOW: blob.append((np.clip(sd[k].numpy() / mx[k], -1, 1) * 127 + 128).astype(np.uint8).ravel())
    film['frames'].append(fr); prev = sd
np.concatenate(blob).tofile(f'{OUT}/film.bin')
out['film'] = film

# ---------------------------------------------------------------- project history (public leaderboard, from the user's reports)
out['history'] = [
    ['2026-10-13', 'A', 0.6563, 'GRU 1x128 distillato'], ['2026-10-13', 'A2', 0.6583, 'GRU, insegnante GRU+TCN'], ['2026-10-13', 'B2', 0.6587, 'A2 + validazione'],
    ['2026-10-14', 'A4', 0.6598, 'GRU 1x256'], ['2026-10-15', 'A9', 0.6588, 'LRU profonda'], ['2026-10-15', 'A10', 0.6592, 'LRU, 14 epoche'],
    ['2026-10-15', 'A13', 0.6616, 'minGRU 2x192'], ['2026-10-16', 'A14', 0.66097, 'minGRU chrono'], ['2026-10-16', 'U17', 0.66279, 'kernel C + unmix dei volumi'],
    ['2026-10-17', 'BU17', 0.66396, 'U17 + validazione'], ['2026-10-18', 'U19', 0.66327, '3 minGRU, insegnante 10'], ['2026-10-18', 'BU19', 0.66420, 'U19 + validazione'],
    ['2026-10-18', 'N1', 0.66133, 'senza pesi della maschera'], ['2026-10-18', 'U20', 0.66379, 'encoder condiviso'], ['2026-10-19', 'U23', 0.66366, 'encoder gerarchico'],
    ['2026-10-19', 'BV3', 0.66523, 'validazione x3 (recenza)'], ['2026-10-19', 'BV3F', 0.66566, '+ rifinitura sulla validazione'], ['2026-10-19', 'BV10', 0.66437, 'validazione x10: troppo'],
    ['2026-10-19', 'BV3FL', 0.65426, 'rifinitura solo etichette: memorizza'], ['2026-10-20', 'BV3RF', 0.66590, 'insegnante consapevole della recenza'],
    ['2026-10-20', 'BV3R2F', 0.66616, 'insegnante di recenza forte'], ['2026-10-20', 'FNF', 0.66552, 'encoder stretti + tutto il train'], ['2026-10-20', 'BV3GF', 0.66629, 'obiettivi di recenza di 2a generazione'],
    ['2026-10-21', 'RT2', 0.66644, 'instradato: A = BV3GF x2, B = LX x4 (contesto lento)'], ['2026-10-21', 'RT3', 0.66593, 'instradato con B a memoria più lunga'],
    ['2026-10-21', 'RT2b', 0.66627, 'come RT2, altri semi (misura del rumore)'], ['2026-10-23', 'RT8c', 0.66504, 'B a 3 strati + finestre casuali'],
    ['2026-10-23', 'RT9', 0.66579, 'B a memoria lunga (HP03)'], ['2026-10-23', 'RT6', 0.66569, 'B con parametri HP07'], ['2026-10-23', 'RT10', 0.66558, 'B HP07 + weight decay 0,06'],
    ['2026-10-24', 'RT14', 0.66619, 'B di RT2 con encoder 160'], ['2026-10-24', 'RT16', 0.66656, 'B di RT2 con weight decay 0,003 (migliore)'],
    ['2026-10-24', 'RT26', 0.66648, 'B di RT2 con weight decay 0,001'], ['2026-10-24', 'RT17', 0.66646, 'B di RT2 con insegnante più leggero (45)'],
    ['2026-10-24', 'RT21', 0.66633, 'B di RT2 con insegnante più forte (90)'],
    ['2026-10-25', 'RT29', 0.66797, 'maestro nuovo: modelli dalle etichette fermati presto (migliore)'],
    ['2026-10-25', 'RT31', 0.66643, 'come RT29 ma tick grande solo maestro nuovo (la diversità serve)'],
    ['2026-10-25', 'RT32', 0.66822, 'maestro con TCN per il tick grande, pacchetto più leggero (migliore, 48 min)'],
    ['2026-10-25', 'RT33', 0.66776, 'tick grande con tre maestri (il terzo non aiuta)'],
    ['2026-10-25', 'RT34', 0.66763, 'scomposizione: tick piccoli maestro nuovo, tick grande solo vecchio']]
out['leader'] = dict(top=0.67243, n10=0.66987, n20=0.66867, date='2026-10-19')
json.dump(out, open(f'{OUT}/train.json', 'w'), separators=(',', ':'))
print('frames', len(film['frames']), 'runs', [r['name'] for r in out['runs']])
