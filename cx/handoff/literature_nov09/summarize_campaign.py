"""Render all fixed outcomes only after all three campaign reports exist."""
import json
from pathlib import Path

from campaign_manifest import inventory, artifact, write_final_manifest

HERE = Path(__file__).resolve().parent


def main():
    manifest = inventory(final=True)
    results = {group: json.loads(Path(record['path']).read_text())
               for group, record in manifest['final_reports'].items()}
    summary = {
        'scope': {'academic_works_cited': 23, 'challenge_profiles': 14,
                  'external_challenges_or_tournaments': 13,
                  'successful_training_runs': manifest['successful_training_runs'],
                  'failed_runtime_attempts': manifest['failed_training_attempts']},
        'reports': manifest['final_reports'],
        'replay': results['replay'],
        'full_training_comparisons': {},
        'public_result': {'historical_best': 0.66854, 'safe_reference_RT80': 0.66853,
                          'new_public_submission_in_this_campaign': False},
    }
    lines = [
        'RICERCA SCIENTIFICA E CHALLENGE — CONFRONTI COMPLETI',
        '',
        '23 lavori accademici citati con diversa profondità di lettura; 14 schede',
        'di challenge/torneo (13 esterne + Connectome). Non una revisione esaustiva',
        'o una replica di tutti i lavori. Fonti e decisioni: RESEARCH_SYNTHESIS.txt.',
        '',
        '24 training completati: 8 adattamenti replay di una epoca, 8 training',
        'R-Drop e 8 training denoising con epochs=8. Un tentativo R-Drop fallito',
        'prima della prima valutazione per errore CUDA è archiviato separatamente.',
        'La causa resta non identificata; guardie runtime e prove di parità sono',
        'documentate. Nessun nuovo punteggio pubblico è prodotto da questi confronti.',
        '',
        'REPLAY DEL GRADIENTE — V1 SOLTANTO',
    ]
    replay = results['replay']
    scores = replay['ensemble_scores']
    lines.append(f"Ensemble controllo {scores['control']:.9f}, gradiente {scores['gradient']:.9f}, parent {scores['parent']:.9f}.")
    for key in ('ensemble_gradient_vs_control', 'ensemble_gradient_vs_parent'):
        comparison = replay[key]
        lo, hi = comparison['ci95']
        lines.append(f"{key}: {comparison['delta']:+.9f}, IC95 [{lo:+.9f}, {hi:+.9f}].")
    lines.extend([
        f"Gate preregistrato superato: {replay['gate_passed']}.",
        'Il risultato riguarda adattamento di una epoca, non ogni possibile training da zero.',
    ])
    for method in ('rdrop', 'dae'):
        report = results[method]
        summary['full_training_comparisons'][method] = {
            'ensembles': report['ensembles'], 'comparisons': report['comparisons'],
            'paired_seed_deltas': report['paired_seed_deltas'],
            'limitations': report['limitations'],
        }
        lines.extend(['', method.upper() + ' — QUATTRO SEMI PER BRACCIO'])
        for variant, label in (('own', 'BF16'), ('export', 'FP32 senza TF32')):
            lines.append(label + ', bs4/chunk1000:')
            for alpha in (0, 1):
                met = report['ensembles'][f'alpha{alpha}.{variant}']['metrics']
                lines.append(f"  alpha{alpha}: ALL {met['all_valid']:.9f}, V2 {met['V2']:.9f}, clean737 {met['V2_clean737']:.9f}")
            for name, comparison in report['comparisons'][variant].items():
                boot = comparison['paired_sequence_bootstrap']['V2']
                lo, hi = boot['ci95']
                lines.append(f"  {name}, V2: {boot['delta']:+.9f}, IC95 [{lo:+.9f}, {hi:+.9f}]")
            deltas = report['paired_seed_deltas'][variant]
            lines.append('  Delta candidato-controllo V2 per seme: ' + ', '.join(
                f"{seed}: {deltas[str(seed)]['V2']:+.9f}" for seed in (300, 400, 500, 600)))
    lines.extend([
        '', 'COME INTERPRETARE I NUMERI',
        'Alpha1-alpha0 isola la loss aggiuntiva; il confronto con LE8T misura utilità',
        'rispetto alla ricetta precedente. Sono due domande diverse. Entrambe le',
        'precisioni, tutti i semi e i confronti prefissati sono riportati.',
        'LE8T4 è il controllo con inferenza omogenea. Legacy8 usa otto membri e',
        'cache BF16 storiche con shape/storage diversi: riferimento supplementare.',
        'IC95: resampling appaiato di sequenze intere, condizionato ai modelli.',
        'V2 è storicamente riutilizzata; gli intervalli non correggono tutta la',
        'ricerca precedente né misurano tutta la variabilità fra training.',
        'clean737 e i regimi sono diagnostici. Non sono nuovi test finali intatti.',
        'I report JSON separati includono tutti i regimi e la provenienza delle cache.',
        '', 'ESECUZIONE E CORREZIONI',
        'R-Drop eseguito sulla box principale; DAE sulla seconda RTX4090 già accesa,',
        'con ambiente copiato, dati SHA256 identici e smoke GPU locale/remoto al bit.',
        'Nessun nuovo noleggio. Import dei checkpoint verificato; inferenza finale',
        'sulla box principale. Dettagli: remote_setup/ e campaign_manifest.json.',
        'Il brief RT80 è stato corretto: i cinque pesi effettivi usano floor .1 nel',
        'passo F, non zero. validonly=v1 usa pesi uniformi; validonly=true usa la',
        'vera maschera su V1. Alcuni vecchi teacher OOF hanno antenati V2 e non',
        'costituiscono un giudice V2 pulito. Queste scoperte non sono nuovi score.',
        '', 'ARTEFATTI',
        'summary.json: risultati strutturati e tutti i confronti fissati.',
        'campaign_manifest.json: 24 run, tempi, hash e tentativo fallito distinto.',
        'RESEARCH_SYNTHESIS.txt: fonti, metodi, ragioni delle selezioni e dei rifiuti.',
        'READOUT_GUIDE.txt: metrica, controlli, incertezza e limiti della promozione.',
        'PRODUCTION_TRANSFER_PLAN.txt: passi condizionati a una leva confermata.',
    ])
    summary['generator'] = artifact(Path(__file__))
    summary['campaign_manifest'] = artifact(write_final_manifest(manifest))
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    (HERE / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'status': 'all_fixed_results_rendered', 'out': str(HERE / 'RESULTS.txt')}))


if __name__ == '__main__':
    main()
