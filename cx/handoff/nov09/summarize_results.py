"""Build the final audit table from completed, independently scored experiments."""
from pathlib import Path
import json

ROOT = Path('/workspace/cx')
OUT = ROOT / 'handoff/nov09/results'
EXPERIMENTS = [
    ('FP32 completo', 'N9FP', 'fp32_final.json'),
    ('Solo Unmix FP32', 'N9UM', 'unmix_final.json'),
    ('Pesi selezione CYF', 'N9MASK', 'mask_final.json'),
    ('Interleaving 8 coorti', 'N9IL', 'interleave_final.json'),
]


def main():
    records = []
    baseline = None
    for title, prefix, filename in EXPERIMENTS:
        report = json.loads((OUT / filename).read_text())
        expected = {f'{prefix}_s{s}' for s in (300, 400, 500, 600)}
        own = report['ensembles'][prefix + '.own']
        exported = report['ensembles'][prefix + '.export']
        assert set(own['members']) == expected
        assert set(exported['members']) == expected
        for name in expected:
            directory = ROOT / 'handoff/nov09_eval' if prefix == 'N9MASK' else OUT
            state = json.loads((directory / (name + '.status.json')).read_text())
            assert state['state'] == 'complete' and state['exit_code'] == 0
        if baseline is None:
            baseline = report['baseline']
        else:
            assert baseline == report['baseline']
        records.append(dict(title=title, prefix=prefix, source=filename,
                            own=own, export=exported))

    table = ['AUDIT E TEST COMPLETATI — 9 NOVEMBRE 2026', '',
             'Esito: nessuna delle quattro varianti conferma una leva da +0.002.',
             'Nessun nuovo pacchetto o invio sul sito; RT80/RT70a restano i riferimenti di produzione.',
             'Sedici training completati senza errori, con massimo tre training contemporanei.', '',
             'Giudice: membri KD0 addestrati solo su train; checkpoint scelto su V1.',
             'Quattro semi per variante (300/400/500/600), ricetta LE8T a 8 epoche.',
             'Le metriche sono locali: non sono risultati del leaderboard.', '',
             'Variante                    ALL valid     V2           V2 esclusa sonda737']
    for tag in ('ensemble8', 'first4_s300_s600', 'last4_s700_s1000'):
        m = baseline[tag]
        table.append(f'{tag:27s} {m["all_valid"]:.8f}   {m["V2"]:.8f}   {m["V2_clean737"]:.8f}')
    for record in records:
        m = record['own']['metrics']
        table.append(f'{record["title"]:27s} {m["all_valid"]:.8f}   {m["V2"]:.8f}   {m["V2_clean737"]:.8f}')
    supplemental = json.loads((ROOT / 'handoff/nov09_data/pctl_control_report.json').read_text())
    m = supplemental['ensemble']['metrics']
    table += ['', 'Riferimento supplementare graph1/fast1, noto debole:',
              f'PCTL4                       {m["all_valid"]:.8f}   {m["V2"]:.8f}   {m["V2_clean737"]:.8f}',
              'PCTL4 perde .001008 rispetto LE8T8; il vecchio -.0007 era rispetto ai gruppi LE8T4.']
    precision_control = json.loads((OUT / 'baseline_precision_final.json').read_text())
    table += ['', 'CONFRONTO A INFERENZA FP32 IDENTICA, QUATTRO MEMBRI',
              'Variante                    ALL valid     V2           V2 esclusa sonda737']
    fp_control = precision_control['ensembles']['LE8T.export']['metrics']
    table.append(f'LE8T4 export FP32            {fp_control["all_valid"]:.8f}   {fp_control["V2"]:.8f}   {fp_control["V2_clean737"]:.8f}')
    for record in records:
        m = record['export']['metrics']
        table.append(f'{record["title"]:27s} {m["all_valid"]:.8f}   {m["V2"]:.8f}   {m["V2_clean737"]:.8f}')
        record['export_delta_vs_homogeneous_LE8T4'] = {k: m[k] - fp_control[k] for k in m}
    combined = json.loads((ROOT / 'handoff/nov09_data/combined_final.json').read_text())
    table += ['', 'COMPLEMENTARITA: CONFRONTI PREFISSATI SENZA OTTIMIZZARE I PESI']
    for variant, groups in combined['ensembles'].items():
        for group, entry in groups.items():
            m = entry['metrics']
            table.append(f'{variant}.{group}: ALL {m["all_valid"]:.8f}; V2 {m["V2"]:.8f}; delta V2 vs LE8T8 {m["V2"]-baseline["ensemble8"]["V2"]:+.8f}')
    table += ['Il piccolo vantaggio aumenta il numero di membri: non isola una leva strutturale a pari dimensione.',
              'export.all24 combina sedici predizioni FP32 e otto cache storiche BF16.',
              'Dettagli e intervalli: handoff/nov09_data/combined_final.json.']
    table += ['', 'DETTAGLIO DELLE DIFFERENZE']
    for record in records:
        own, exported = record['own'], record['export']
        table += ['', record['title'], 'Fonte: ' + str(OUT / record['source'])]
        for comparator in ('vs_legacy8', 'vs_legacy4_s300_s600', 'vs_legacy4_s700_s1000'):
            deltas = own[comparator]['delta_by_slice']
            table.append(f'  {comparator}: ALL {deltas["all_valid"]:+.8f}; V2 {deltas["V2"]:+.8f}; clean737 {deltas["V2_clean737"]:+.8f}')
        for split in ('all_valid', 'V2', 'V2_clean737'):
            ci = own['vs_legacy8'][split]['ci95']
            table.append(f'  IC95% delta vs 8, bootstrap sequenze {split}: [{ci[0]:+.8f}, {ci[1]:+.8f}]')
        delta = own['vs_legacy8']['delta_by_slice']
        table.append('  Regimi vs 8: ' + '; '.join(f'{r} {delta[r]:+.8f}' for r in ('r0','r1','r2','r3','r3_noc1')))
        table.append(f'  Inferenza FP32: V2 {exported["metrics"]["V2"]:.8f}; delta vs propria precisione {exported["metrics"]["V2"] - own["metrics"]["V2"]:+.8f}')
        for weight, mix in own['mixed_with_legacy8'].items():
            delta = mix['delta_by_slice']
            table.append(f'  Miscela peso {weight} con legacy8: ALL {delta["all_valid"]:+.8f}; V2 {delta["V2"]:+.8f}; clean737 {delta["V2_clean737"]:+.8f}')
    table += ['', 'LIMITI DI INTERPRETAZIONE',
              '- Il bootstrap ricampiona sequenze intere, non l’incertezza dei semi di training.',
              '- V1 è usato per scegliere il checkpoint; V2 è il confronto meno selezionato.',
              '- 200 sequenze V2 sono state usate per la sonda di selezione: clean737 le esclude.',
              '- clean737 significa esclusione da quella sonda, non un holdout mai consultato nella ricerca precedente.',
              '- Le due baseline a quattro semi controllano il diverso numero di membri.',
              '- Il confronto con checkpoint storici non isola perfettamente ogni modifica: non esiste un controllo contemporaneo identico per ogni corsia.',
              '- Cache storiche: chunk5000; nuove predizioni: chunk1000. La numerica BF16 di Unmix dipende dalla dimensione delle operazioni.',
              '- La seconda tabella ricalcola quattro checkpoint LE8T con identica inferenza FP32. Non sono disponibili gli altri quattro checkpoint per rifare LE8T8.',
              '- Il risultato dipende dal periodo: nessun delta locale viene presentato come score sul sito.',
              '- Sono conservate tutte le varianti e tutti i semi, senza selezione dei soli risultati positivi.', '']
    fix = json.loads((ROOT / 'handoff/nov09_pipeline/amp_fix_gpu_check.json').read_text())
    assert fix['status'] == 'passed'
    table += ['ERRORI TROVATI E CORREZIONI',
              '- CUDA Graph ignorava --amp 0. Corretto train.py; predict ora accetta amp=True e la valutazione rispetta il flag.',
              '- Test GPU: comportamento predefinito, predizioni e quattro update AdamW identici al bit; AMP0 usa realmente float32.',
              '- Backup: handoff/nov09/core_before_amp_fix. Prova: handoff/nov09_pipeline/amp_fix_gpu_check.json.',
              '- La maschera di produzione viene dal GRU causale maskmodel.py, non dal BiGRU target/futuro indicato nel vecchio brief.',
              '- Provenienza corretta: runs/mask.pt, generato da maskmodel.py; fingerprint numerico verificato.',
              '- Unmix sotto BF16 dipende dalla dimensione delle operazioni: cache numericamente diverse possono avere metriche quasi uguali.',
              '- Quaranta cache canoniche bs4/chunk1000 verificate prima della patch; snapshot con hash effettivi conservato.',
              '- Guardia cache integrata nell’evaluator: checkpoint, precisione, batch, chunk, dtype e layout devono coincidere.',
              '- Lo scoring senza --predict conserva la provenienza storica; --predict richiede anche hash del codice corrente identici.',
              '- Verifica della guardia: 40 cache storiche accettate; batch/chunk errati e codice diverso per nuova inferenza rifiutati.',
              '- Il vecchio accordo tra modelli e le sonde nulle non dimostrano un limite generale dell’informazione causale.',
              '', 'Registri aggiornati: LIBRO_NERO.md, PLAN.md e /workspace/PROMPT_NUOVO_AGENTE_11-09.md.',
              'Tutte le code di training sono terminate; nessuno spegnimento dell’istanza.', '']
    target = ROOT / 'handoff/nov09/RESULTS.txt'
    target.write_text('\n'.join(table))
    (OUT / 'summary.json').write_text(json.dumps(dict(baseline=baseline, experiments=records, supplemental=supplemental, precision_control=precision_control, combined=combined, amp_fix=fix), indent=2) + '\n')
    print('\n'.join(table[:16]))
    print('Rapporto completo:', target)


if __name__ == '__main__':
    main()
