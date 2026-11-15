AUDIT CONCLUSO — 9 NOVEMBRE 2026

Partire da RESULTS.txt per risultati, confronti omogenei, incertezza e decisione.
I JSON completi sono in results/; la complementarità è in ../nov09_data/combined_final.json.

Sedici training completati: quattro semi per N9FP, N9UM, N9MASK e N9IL.
Nessuna leva da +0.002 confermata e nessun nuovo pacchetto di submission.
Tutte le code supervisor di questo audit sono terminate e non si riavviano automaticamente.

Il bug --amp 0 è corretto in train.py/common.py. Backup dei quattro file in
core_before_amp_fix/, diff e manifest applicato in ../nov09_pipeline/.
La verifica GPU amp_fix_gpu_check.json dimostra parità al bit del percorso
predefinito e l’effettivo utilizzo di float32 con amp0.

Le 40 cache canoniche hanno bs4/chunk1000 e sidecar provenance; i pilot bs8
sono conservati in results/pilot_bs8. Le cache q_ originali non sono state modificate.
La guardia è integrata in ../nov09_pipeline/evaluate_precision.py:
- senza --predict legge artefatti storici e conserva i loro hash del codice;
- con --predict richiede anche hash del codice corrente identici;
- configurazioni bs/chunk/precisione/checkpoint diverse sono rifiutate.
Per nuova inferenza dopo modifiche al codice usare un nuovo --out, preservando
questi artefatti. Il default dell’evaluator è ora bs4/chunk1000.
La modifica AMP è successiva alle predizioni: i vecchi hash nella provenance
sono intenzionali e sono stati verificati prima dell’applicazione.

Registri aggiornati: /workspace/cx/LIBRO_NERO.md, /workspace/cx/PLAN.md,
/workspace/PROMPT_NUOVO_AGENTE_11-09.md.
