"""Readout-only patch of a WorldLOB5 checkpoint (no retraining): per-regime temperature of the per-bucket logits and per-regime weight w15 between the 15-bin and the 32-bin readout.
The effective head of regime r is head.weight + r_head_dw[r] (bias: head.bias + r_head_db[r]); dividing the first hz*2*47 rows by T is a temperature T on those logits (gate rows untouched).
usage: patch_ro.py IN.pt OUT.pt [T:r=val ...] [W:r=val ...]      e.g.  patch_ro.py a.pt b.pt T:3=1.1 W:2=0.0"""
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); sd = ck['sd']; hz = int(ck['cfg'].get('hz', 5)); n = hz * 2 * 47
assert sd['head.weight'].shape[0] == n + hz and sd['r_head_dw'].shape[1] == n + hz, (sd['head.weight'].shape, sd['r_head_dw'].shape)
for a in sys.argv[3:]:
    kind, rest = a.split(':'); r, v = rest.split('='); r = int(r); v = float(v)
    if kind == 'T':
        hw = sd['head.weight'].double(); hb = sd['head.bias'].double(); dw = sd['r_head_dw'].double(); db = sd['r_head_db'].double()
        dw[r, :n] = (hw[:n] + dw[r, :n]) / v - hw[:n]; db[r, :n] = (hb[:n] + db[r, :n]) / v - hb[:n]
        sd['r_head_dw'] = dw.to(sd['r_head_dw'].dtype); sd['r_head_db'] = db.to(sd['r_head_db'].dtype); print(f'temperature {v} on the logits of regime {r}')
    elif kind == 'W':
        w = sd['w15'].clone(); print(f'w15[{r}] {float(w[r]):.3f} -> {v}'); w[r] = v; sd['w15'] = w
    else: raise SystemExit('unknown ' + a)
ck['ro_patch'] = ' '.join(sys.argv[3:]); torch.save(ck, sys.argv[2]); print('saved', sys.argv[2], '| w15 =', [round(float(x), 3) for x in sd['w15']])
