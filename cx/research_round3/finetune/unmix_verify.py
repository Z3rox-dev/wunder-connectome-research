"""CPU-only checks after the fixed representation screen."""
import json
from pathlib import Path
import numpy as np
import torch
from unmix_screen import HERE, OUT, SOURCE, Net, sha


def corr(a):
    s = a.sum(0)
    _, y, p, yy, pp, yp = (s/s[:, :1]).T
    return (yp-y*p)/np.sqrt((yy-y*y)*(pp-p*p))


def main():
    torch.set_num_threads(1)
    protocol = json.loads((OUT/'protocol.json').read_text())
    for path, expected in protocol['source_hashes'].items():
        assert sha(path) == expected
    source = torch.load(SOURCE, map_location='cpu', weights_only=False)
    model = Net(source['dscale'], **source['cfg'])
    model.load_state_dict(source['sd'])
    buffers = set(dict(model.named_buffers()))
    blocks = model.feat.um.blocks
    control_stats = np.load(HERE/'lambda_0.01_s81103/epoch3_v1_moments.npy')
    control_score = float(corr(control_stats).mean())
    assert abs(control_score-protocol['control_score']) < 1e-12
    rows = {}
    for mode in protocol['modes']:
        work = OUT/mode
        result = json.loads((work/'result.json').read_text())
        ck = torch.load(work/'epoch3.pt', map_location='cpu', weights_only=False)
        assert sha(work/'epoch3.pt') == result['checkpoint_sha256']
        assert ck['manifest']['protocol_sha256'] == sha(OUT/'protocol.json')
        assert ck['cfg'] == source['cfg']
        assert np.array_equal(np.asarray(ck['dscale']), np.asarray(source['dscale']))
        assert ck['manifest']['fit_indices'] == protocol['fit_indices']
        assert ck['manifest']['tune_indices'] == protocol['tune_indices']
        assert set(ck['sd']) == set(source['sd'])
        assert all(torch.isfinite(v).all() for v in ck['sd'].values())
        mutable = {f'feat.um.W{i}' for i in range(4)}
        if mode == 'w_spline':
            mutable |= {f'feat.um.{k}{i}' for k in ['sl','cum'] for i in range(4)}
        for name in buffers-mutable:
            assert torch.equal(ck['sd'][name], source['sd'][name]), name
        model.load_state_dict(ck['sd'], strict=True)
        assert not any(name.startswith('feat.um.') for name, _ in model.named_parameters())
        stats = np.load(work/'epoch3_v1_moments.npy')
        assert stats.shape == (312, 2, 6)
        targets = corr(stats)
        assert abs(targets.mean()-result['score']) < 1e-12
        details = []
        for i, _, K, a, b in blocks:
            sl, cum, W = [ck['sd'][f'feat.um.{k}{i}'] for k in ['sl','cum','W']]
            sl0, cum0, W0 = [source['sd'][f'feat.um.{k}{i}'] for k in ['sl','cum','W']]
            assert not torch.equal(W,W0)
            assert torch.all(sl > 0) and torch.all(torch.diff(cum,dim=1) > 0)
            residual = torch.diff(cum.double(), dim=1)-sl.double()*((b-a)/K)
            old_residual = torch.diff(cum0.double(), dim=1)-sl0.double()*((b-a)/K)
            if mode == 'w_spline':
                corrected = cum0 + torch.cat([torch.zeros_like(sl[:,:1]), (sl-sl0).cumsum(1)],1)*((b-a)/K)
                assert torch.equal(cum, corrected)
                logdelta = torch.log(sl/sl0)
                assert float((logdelta-logdelta[:1]).abs().max()) < 1e-6
                assert float(logdelta.abs().max()) > 0
            else:
                assert torch.equal(sl,sl0) and torch.equal(cum,cum0)
            details.append({'block':i, 'W_squared_distance':float((W-W0).square().sum()),
                            'max_abs_knot_jump':float(residual.abs().max()),
                            'source_max_abs_knot_jump':float(old_residual.abs().max()),
                            'negative_knot_jumps':int((residual < 0).sum()),
                            'minimum_slope':float(sl.min())})
        rows[mode] = {**result, 'targets':targets.tolist(), 'score_error':abs(float(targets.mean())-result['score']),
                      'fixed_buffers_identical':True, 'standard_loader_schema_unchanged':True,
                      'exported_unmix_remains_buffers':True, 'blocks':details}
    best = max(protocol['modes'], key=lambda m: rows[m]['score'])
    summary = {'protocol_sha256':sha(OUT/'protocol.json'), 'control_score':control_score,
               'rows':rows, 'best_mode':best, 'advance':rows[best]['passes_threshold'],
               'rule':'epoch3 fixed; > control + .0002; no V2 reads',
               'spline_precision':'Positive segment slopes; legacy rounding produces knot jumps of a few e-6. Not mathematically exact global monotonicity.',
               'script_sha256':sha(__file__)}
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'selection.json').write_text(json.dumps({'best_mode':best,'advance':summary['advance'],'score':rows[best]['score'],
                                                'protocol_sha256':summary['protocol_sha256']},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':main()
