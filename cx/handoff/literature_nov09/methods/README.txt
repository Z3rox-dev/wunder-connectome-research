Stato al9novembre2026: ricerca e sonda completate, screen preparato, NON lanciato.

RESEARCH.txt / bibliography.json: otto fonti primarie lette, limiti e confronto
con LIBRO_NERO, PLAN, round2/round3 e campagna nov09. B2P/globalPearson ritirato
come novità perché già implementato e negativo. H2 two-hot resta bassa prior.
GLOBAL_PEARSON_DERIVATION.txt: formula pesata, sei momenti, distinzioni dal gmom.

TBPTT_RESULTS.txt: lettura completa della sonda e QA.
tbptt_boundary_results.json: sonda valida a pesi fissi, due checkpoint,
20–21% errore relativo gradiente da detach1000; replay256 riduce a9% circa.
tbptt_boundary_initial_invalid.json: NON usare come risultato; conservato
per audit della prima sonda che non aveva rimosso l'internal detach di minGRU.
probe_tbptt_boundary.py: codice sonda, nessun optimizerstep.

SCREEN_PROTOCOL.txt: quattro coppie,1ep,lr1e-4, parentLE8T, V1 soltanto, gate
fissato da root prima degli score. CPU inferenza invariata.
replay_step.py / train_replay.py: implementazione in memoria, core intatti.
run_replay.py / cx_literature_replay.conf: runner1worker e supervisor proposti.
evaluate_replay_screen.py: CPU-only, scoredV1+provenance, metriche+bootstrap+gate.

QA:
replay_check.json: forward/loss uguali fra bracci, graph/eager bit-identici dopo
40update per braccio, stati/snapshot corretti e distinti.
replay_launcher_*_smoke.log: launcher reale40step a bs16; evalstub e nomiSMOKE.
replay_benchmark.json: bs16,200step steady, baseline7.00ms, no-grad9.78ms,
grad10.93ms; circa669MiB allocati/822MiB riservati per replaygrad.
replay_runner_checks.json: lock, overwrite, source drift, resume, startup failure.
replay_screen_compile_check.log: trasformazione finaleV1 compilata CPU.

Lancio solo da root dopo revisione/coordination GPU:
  /venv/main/bin/python -u handoff/literature_nov09/methods/run_replay.py --workers 1
Il runner non usa GPU finché avviato e non è stato aggiunto a supervisor.
Valutazione dopo tutti gli otto job:
  /venv/main/bin/python handoff/literature_nov09/methods/evaluate_replay_screen.py

Nessun file core o registro modificato da questo agente. Hardening preparato: pool
privati distinti per first/continuing nella sola copia in memoria. QA privata
eseguita e PASS: replay_check_private.json. PoolID distinti; pesi, gradienti
finali e stati bit-identici eager/graph dopo40update per braccio. Anche clearing
last_o vs riferimento retained dà parità esatta. Il runner richiede questo QA
e hash sorgenti coerenti. Il precedente
replay_check.json e benchmark descrivono il percorso shared, conservati per audit.
La causa del crash raro R-Drop non è stata identificata.
