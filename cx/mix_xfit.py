"""Cross-fitted near/far mixture of a VALID teacher (for the F-step, whose teacher must not contain memorised valid labels).
V2 sequences use the experts/gates trained on train + V1 (set V); V1 sequences use those trained on train + V2 (set W). Same formula and amplitude normalisation as mix_teacher3.py.
usage: python mix_xfit.py OUT FAR_SUFFIX NEARV1,.. GATEV1,.. NEARW1,.. GATEW1,.. "ca,cb,a;..x4" [OUTDIR]"""
import sys, os, numpy as np, torch
from common import *
out, farsuf = sys.argv[1], sys.argv[2]; SV = (sys.argv[3].split(','), sys.argv[4].split(',')); SW = (sys.argv[5].split(','), sys.argv[6].split(','))
co = np.array([[float(v) for v in c.split(',')] for c in sys.argv[7].split(';')], np.float32); OD = (sys.argv[8].rstrip('/') + '/') if len(sys.argv) > 8 else D
VX, VY = load('valid'); UN = np.array([0.125, 0.241, 0.469, 0.657]); sp = splits(); CO = torch.tensor(co).cuda()
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m
FAR = None
for f in (f'/dev/shm/valid_tch{farsuf}.npy', D + f'valid_tch{farsuf}.npy'):
    if os.path.exists(f): FAR = np.load(f, mmap_mode='r'); break
vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); mv = np.zeros((len(VX), L, 2), np.float32)
@torch.no_grad()
def run(models, seqs):
    NM = [ld(n) for n in models[0]]; GM = [ld(n) for n in models[1]]
    for i in range(0, len(seqs), 32):
        idx = seqs[i:i + 32]; x = torch.from_numpy(np.asarray(VX[idx])).cuda().float(); pn = 0; g = 0
        for m in NM + GM:
            st = None; ps = []
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): oo, st = Net.forward(m, x[:, t:t + 5000], st)
                ps.append(oo.float())
            oo = torch.cat(ps, 1)
            if getattr(m, 'hz', 0): g = g + oo[..., 2 + 2 * m.dist + m.hz * 2 * m.dist:].softmax(-1)
            else: pn = pn + oo[..., :2]
        pn = pn / len(NM); g = g / len(GM); c = CO[torch.from_numpy(vreg[idx]).cuda()]
        w = (c[:, 0:1] * g[..., 0] + c[:, 1:2] * (g[..., 1] if g.shape[-1] > 2 else 0)).clamp(0, 1)[..., None]
        mv[idx] = (w * c[:, 2:3, None] * pn + (1 - w) * torch.from_numpy(np.asarray(FAR[idx]).astype(np.float32)).cuda()).cpu().numpy()
    del NM, GM; torch.cuda.empty_cache()
run(SV, sp['v2']); run(SW, sp['v1'])
VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); VM[:, :WARM] = False; fa = np.asarray(FAR[:]).astype(np.float32)
ratio = np.array([np.sqrt((mv[vreg == k][VM[vreg == k]] ** 2).mean() / (fa[vreg == k][VM[vreg == k]] ** 2).mean()) for k in range(4)], np.float32); print('rms ratio mix/FAR per regime', ratio.round(4))
mv /= ratio[vreg][:, None, None]; np.save(OD + f'valid_tch{out}.npy', mv.astype(np.float16))
yv = np.asarray(VY[:]); v2 = np.zeros(len(VX), bool); v2[sp['v2']] = True
cells = [('ALL', vreg >= 0), ('V1', ~v2), ('V2', v2)] + [(f'r{k}', vreg == k) for k in range(4)]
print('valid   ' + ' '.join(f'{n:>8s}' for n, _ in cells)); print('FAR     ' + ' '.join(f'{score(yv[s], fa[s], VM[s])[0]:8.4f}' for _, s in cells)); print('MIX     ' + ' '.join(f'{score(yv[s], mv[s], VM[s])[0]:8.4f}' for _, s in cells)); print('DONE')
