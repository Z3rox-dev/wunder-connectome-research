# Fase 4 — Mappa della prevedibilità (riassunto del fork, salvato dal principale)

Base: tutte le righe valutate di validazione (3,53M, 1873 seq), modello = media 8 LE8T solo-train (forensic_base.npy) = .6933; stime metà→altra metà (V1↔V2); tabelle dal train su 3500 seq (22M righe pesate con train_pm).

## NUOVO — decodifiche lineari
- Spread: regressione lineare sulle 22 colonne prezzo → esatto 100% tick grande, 99,98% .469, ~97% .241/.125 (spread_w.npy).
- Direzione di ogni cambio di quota i0 (segno Δmid) decodificabile linearmente dalle differenze delle colonne prezzo: 100% tick grande, 95% .469, 93% .241, 83% .125 (dir_w.npy) → percorso del mid in tick ricostruibile in modo causale.
- Componenti unmix delle code migliori (u[:,4] bid, u[:,54] ask) = MENO la grandezza della coda.

## Peso e punteggio
| Cella | Peso % | Quota punteggio % | WP | WP tocco |
|---|---|---|---|---|
| r0 .125 | 28,2 | 43,3 | .809 | .48 |
| r1 .241 | 15,8 | 20,2 | .780 | .47 |
| r2 .469 | 8,3 | 8,5 | .740 | .32 |
| r3 c0 | 15,4 | 9,3 | .449 | .10 |
| r3 c1 | 12,3 | 6,7 | .406 | .07 |
| r3 c2 | 20,1 | 12,0 | .463 | .11 |
- Tick piccoli: 52% del peso, 72% del punteggio. Tocchi del tick grande: 16,6% del peso totale con corr ~.10 (zona morta).
- Per età dall'ultimo cambio: piccoli calano (r0 .85 → .69 oltre 200 righe); tick grande piatto .44–.50 fino a 200, poi cala (c1 .33). Dettagli: weight_map.md.

## Segnali semplici
- Tick grande: squilibrio code migliori (tabella 20 cassette) .349 contro .444 del modello (79%); corr previsione-squilibrio .83; GBM su 13 feature interpretabili .358 → il resto (.086) viene da storia più ricca. Spread, età, trade, i1 ~0.
- Tick piccoli: GBM 13 feature .60/.66/.58 contro .81/.78/.74; conta la continuazione (direzione ultimo cambio, momento a 10 cambi corr +.20/+.25); nel tick grande leggero ritorno (−.07).
- Curve del modello stessa forma delle etichette, solo più ripide (lettura E[|y|y]/E[|y|]).

## Tabelle per celle
- Tabella pura dal train (43.763 celle) .514 contro .693.
- Correzione del residuo per cella (altra metà), contrazione n0 200/1000/5000: −.0059/−.0010/+.0003; dal train sempre negativa.
- Celle grosse interpretabili: medie dei residui non si ripetono V1↔V2 (corr −.22…+.29) → rumore di sequenza. Nessuna zona battuta da una tabella.

## Calibrazione
- Pendenze t0 .99/.96/.90/.95, t1 .97/.95/.89/.93 (.469 lievemente sovra-esteso, noto). Gradino a p≈−.6 nel tick grande = miscela bimodale tocco/corsa.

File grandi cancellabili: state_train.npy (1,6 GB), state_valid.npy (0,25 GB).
