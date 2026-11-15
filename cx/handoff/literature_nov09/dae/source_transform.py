"""Fail-closed source adapter. Never writes the canonical trainer."""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f'Expected exactly one canonical marker: {old[:100]!r}')
    return source.replace(old, new, 1)


def transform(source, graph_body):
    source = replace_once(source, 'a = ap.parse_args()', '''a = ap.parse_args()
assert a.graph == 1 and a.nb == 15 and a.dist == 1 and a.amp == 1
assert a.kd == 0 and not a.teacher and not a.rblab and not a.tick and not a.crps
assert a.innoise == DAE_NOISE and a.odrop == 0 and a.drop == 0 and a.fdrop == 0
assert a.unmix == 1 and a.cell == 'mingru-H192' and a.hid == 192 and a.layers == 2
assert a.sside == 48 and a.hier == 128 and a.hskip == 0 and a.headmlp == 0
assert a.addvalid == 'v1' and a.vrep == 0 and not a.validonly
assert a.maskw == 'data/train_pm.npy' and a.maskfloor == .1
assert a.opt == 'adamw' and not a.trainp and not a.swa and not a.ema
assert not a.init and not a.compile and not a.nolabel and not a.ssl
_dae_allowed = {'name', 'seed', 'epochs', 'bs', 'chunk', 'evals', 'lr', 'nseq',
                'graph', 'fast', 'cell', 'hid', 'layers', 'dist', 'amp', 'unmix',
                'sside', 'hier', 'addvalid', 'vrep', 'maskw', 'maskfloor', 'innoise'}
_dae_unsupported = [action.dest for action in ap._actions
                    if action.dest not in _dae_allowed and action.dest != 'help'
                    and getattr(a, action.dest) != action.default]
assert not _dae_unsupported, f'DAE recipe rejects changed options: {_dae_unsupported}'
''')
    source = replace_once(source, 'odrop=a.odrop, innoise=a.innoise, jit=a.jit',
                          'odrop=a.odrop, jit=a.jit')
    marker = 'opt = torch.optim.AdamW('
    setup = '''dae_decoder, dae_mean, dae_scale = make_decoder(model, DAE_STATS, dev)
dae_params = list(model.parameters()) + list(dae_decoder.parameters())
print('DAE auxiliary parameters', sum(p.numel() for p in dae_decoder.parameters()), flush=True)
'''
    source = replace_once(source, marker, setup + marker)
    # All auxiliary mechanisms are guarded off, so the sole additional list is ours.
    marker = '+ list(model.parameters()) + (list(AUXH.parameters())'
    source = replace_once(source, marker,
                          '+ dae_params + (list(AUXH.parameters())')
    start_marker = '        def _body(s, first):'
    end_marker = '        def batch(s, x, y, w, M2, tch, rbl, kdr, yce=None):'
    assert source.count(start_marker) == source.count(end_marker) == 1
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    source = source[:start] + graph_body + source[end:]
    source = replace_once(source, 's.params = list(model.parameters()); st =',
                          's.params = dae_params; st =')
    # Separate capture pools are hardening, not an attribution of the R-Drop crash.
    # The matched R-Drop comparison was bit-identical over forty updates.
    source = replace_once(source, 's.g = {}; pool = torch.cuda.graph_pool_handle()',
                          's.g = {}')
    source = replace_once(source,
                          "torch.cuda.graph(g, pool=pool, capture_error_mode='thread_local')",
                          "torch.cuda.graph(g, capture_error_mode='thread_local')")
    marker = "        torch.save(dict(sd=model.state_dict(), cfg=model.cfg, dscale=dscale, hist=hist), f'runs/{a.name}_last.pt')"
    source = replace_once(source, marker, marker + '''
        save_dae_aux(a.name, dae_decoder, e, DAE_ALPHA, DAE_STATS)
''')
    compile(source, '<dae-transformed-trainer>', 'exec')
    return source
