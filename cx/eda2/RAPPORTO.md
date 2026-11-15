# Analisi esplorativa approfondita — 2026-11-01 (sintesi)
Dettagli: eda2/f1_colonne, f2_etichette, f3_sequenze, f4_prevedibilita (findings.md + PNG), eda2/f5_regola (verifica regola etichette).

## Che cosa sono i dati
- Tutte le colonne sono gaussianizzate per rango e mescolate linearmente per blocco; ±5,199 = estremo della trasformazione (timer = 0).
- Prezzi i0/i1: solo FORMA del libro + "eco" dell'ultimo movimento; nessun livello assoluto. Spread decodificabile esattamente (lineare), direzione di ogni cambio quota decodificabile (100% tick grande, 83–95% piccoli) → il percorso del prezzo esiste solo nella memoria del modello.
- a0 = log tempo tra righe; a2/a3 = EMA dell'intensità; a4 = tempo relativo; a5 = tempo dall'ultimo trade; a6 = tempo dall'ultimo cambio quota; a7 = contatore di raffica.
- Ogni regime = una coppia fissa di strumenti (i0, i1). c0/c1/c2 del tick grande = stati del mercato nel tempo (c1 = i1 molto attivo), non strumenti.
- Volumi: in una riga cambia un lato intero (11 colonne) o entrambi. Righe = flusso misto di aggiornamenti dei due strumenti.

## Come nascono le etichette
- Cambiano solo sugli eventi a6. Tocco: (0,−1)/(−1,0)/(−1,−1); corsa: vincente +k, perdente −(s+2j).
- Verifica f5 (percorso ricostruito senza etichette): direzione della corsa = direzione del primo movimento di 2 tick (97%); k = massimo del bid prima di un ritracciamento di 1 tick (89%). Regola completa (tocco vs corsa, j del perdente) non chiusa; somiglia all'esito di due operazioni (acquisto all'ask, vendita al bid) con uscite dipendenti dal percorso futuro.
- Nessun orizzonte fisso (eventi, righe, tempo) riproduce le etichette.
- Maschera: dipende dalle feature; tick grande P(valutata) .139 con spread 1, .009 con spread 2; bassa sulla riga dell'evento, alta dopo ≥20 righe.

## Dove sta il punteggio
| Cella | Peso % | Quota punteggio % | WP |
|---|---|---|---|
| tick .125 | 28,2 | 43,3 | .809 |
| tick .241 | 15,8 | 20,2 | .780 |
| tick .469 | 8,3 | 8,5 | .740 |
| tick grande c0 | 15,4 | 9,3 | .449 |
| tick grande c1 | 12,3 | 6,7 | .406 |
| tick grande c2 | 20,1 | 12,0 | .463 |
- Tick grande: 2/3 del peso sono corse (scommessa su dove si esaurisce il movimento); le righe di tocco = 16,6% del peso totale con correlazione ~.10.
- Lo squilibrio delle code migliori da solo fa il 79% del modello sul tick grande; nei piccoli conta la continuazione (momento).
- Tabelle per celle con 22M righe: nessuna zona dove battono il modello (miglior correzione +.0003, residui per cella non replicano tra metà).

## Verdetto
I dati ora sono capiti a fondo e coerenti con tutte le chiusure del LIBRO. Nessuna fonte di segnale non sfruttata emerge: il modello è già all'ottimo per ogni stato interpretabile.
