"""Post-confirmation descriptive analysis. No fitting and no raw target reads.

Reads frozen hold/V2 sufficient statistics and frozen V2 predictions only.
Does not produce transformed predictions, choose coefficients, or select models.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent/'confirmation/matched_finetune'
FAMILIES = ['head_only', 'combined', 'full_ft', 'b2p']
ALPHAS = dict(head_only=.25, combined=.5, full_ft=.5, b2p=.5)
PAIRS = [('combined_blend', 'head_only_blend'), ('b2p_blend', 'full_ft_blend'),
         ('b2p_pair', 'full_ft_pair'), ('combined_pair', 'b2p_pair')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(s):
    w, y, p, yy, pp, yp = np.moveaxis(s, -1, 0)
    ym, pm = y/w, p/w
    vy, vp = yy/w-ym*ym, pp/w-pm*pm
    return dict(weight=w, ymean=ym, pmean=pm, yvar=vy, pvar=vp,
                corr=(yp/w-ym*pm)/np.sqrt(vy*vp),
                native_weighted_mse=(yy+pp-2*yp)/w)


def lists(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: lists(v) for k, v in value.items()}
    if isinstance(value, list):
        return [lists(v) for v in value]
    return value


def main():
    inputs = [HERE/'moments.npz', HERE/'results.json',
              V2/'supplemental/v2_moments.npz', V2/'supplemental/v2_results.json']
    with np.load(HERE/'moments.npz') as z:
        names = z['names'].tolist()
        holdreg = z['regime'].copy()
        datasets = {kind: ({n: z[kind][i].copy() for i, n in enumerate(names)}, holdreg)
                    for kind in ['uniform', 'train_pm']}
    with np.load(V2/'supplemental/v2_moments.npz') as z:
        datasets['V2_masked'] = ({n: z[n].copy() for n in names}, z['causal_regime'].copy())
    report = dict(kind='Descriptive fixed-result analysis; no fitting or selection', datasets={},
        limitations=['V2 has true scored rows; hold uses uniform or train_pm diagnostics.',
                     'Neither regime mixture nor mask effects can be causally separated here.',
                     'No CE-only arm: ordinary FT already includes batch Pearson, MSE and CE.',
                     'V2 scale/diversity decomposition uses sufficient statistics; one clipped static row makes target0 approximate.',
                     'No hold calibration, transformed prediction, reweighting or coefficient was fitted.'])
    for kind, (stats, reg) in datasets.items():
        total = {n: describe(s.sum(0)) for n, s in stats.items()}
        baseline = total['static']
        item = dict(sequence_count=len(reg), regime_counts=np.bincount(reg, minlength=4),
            weighted_target_mean=baseline['ymean'], weighted_target_sd=np.sqrt(baseline['yvar']),
            regime_target_weight_fraction={str(g): stats['static'][reg == g, :, 0].sum(0)/baseline['weight'] for g in range(4)},
            total=total, comparisons={}, leave_one_regime_out={})
        rng = np.random.RandomState(82103)
        draws = rng.randint(len(reg), size=(3000, len(reg)))
        needed = {n for pair in PAIRS for n in pair}
        boot = {n: np.concatenate([describe(stats[n][draw].sum(1))['corr'] for draw in np.array_split(draws, 30)]) for n in needed}
        for a, b in PAIRS:
            diff = boot[a]-boot[b]
            item['comparisons'][a+'__minus__'+b] = dict(
                target_deltas=total[a]['corr']-total[b]['corr'],
                target_nominal_ci95=np.quantile(diff, [.025, .975], axis=0).T,
                mean_delta=float((total[a]['corr']-total[b]['corr']).mean()))
        for g in range(4):
            item['leave_one_regime_out'][str(g)] = {
                a+'__minus__'+b: float((describe(stats[a][reg != g].sum(0))['corr']-
                                      describe(stats[b][reg != g].sum(0))['corr']).mean()) for a, b in PAIRS}
        report['datasets'][kind] = item
    clipping = {}
    for name in FAMILIES:
        pairfile = V2/f'v2_{name}_pair_predictions.npz'
        blendfile = V2/'supplemental'/f'v2_{name}_blend_predictions.npz'
        inputs += [pairfile, blendfile]
        with np.load(pairfile) as z:
            p = z['prediction']
        with np.load(blendfile) as z:
            b = z['prediction']
            a = float(z['alpha'])
        assert a == ALPHAS[name]
        s = (b-a*p)/(1-a)
        clipping[name] = dict(pair_clipped_rows=(abs(p) >= 2).sum(0),
            static_clipped_rows=(abs(s) >= 2).sum(0), blend_clipped_rows=(abs(b) >= 2).sum(0),
            pair_max_abs=abs(p).max(0), static_max_abs=abs(s).max(0), blend_max_abs=abs(b).max(0))
    report['V2_clipping_diagnostic'] = clipping
    v2 = report['datasets']['V2_masked']['total']
    s = v2['static']
    diversity = {}
    for name in FAMILIES:
        a = ALPHAS[name]
        p, b = v2[name+'_pair'], v2[name+'_blend']
        cov = (b['pvar']-(1-a)**2*s['pvar']-a*a*p['pvar'])/(2*a*(1-a))
        rho = cov/np.sqrt(s['pvar']*p['pvar'])
        ratio = np.sqrt(p['pvar']/s['pvar'])
        partial = (p['corr']-rho*s['corr'])/np.sqrt((1-rho*rho)*(1-s['corr']**2))
        diversity[name] = dict(pair_sd_over_static_sd=ratio, pair_static_corr=rho,
                              target_pair_partial_corr_given_static=partial)
    report['V2_scale_and_diversity'] = diversity
    report['formula'] = 'Var(blend)=(1-a)^2 Var(static)+a^2 Var(pair)+2a(1-a) Cov(static,pair); no fitted coefficient.'
    report['sha256_inputs'] = {str(p): sha(p) for p in inputs}
    (HERE/'moment_analysis.json').write_text(json.dumps(lists(report), indent=2)+'\n')
    print('Wrote descriptive analysis, three datasets, no raw labels or fitting.')


if __name__ == '__main__':
    main()
