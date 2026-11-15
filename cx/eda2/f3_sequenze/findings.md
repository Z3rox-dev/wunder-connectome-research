# Fase 3 — Sequenze, regimi, i0/i1, train/valid (riassunto del fork, salvato dal principale)
- NUOVO: ogni regime = coppia fissa di strumenti (i0, i1); i vettori di cambio dei prezzi si ripetono identici nello stesso regime e mai in un altro; i 573 legami di catena restano nel regime.
- NUOVO: c0/c1/c2 del tick grande NON sono strumenti ma STATI del mercato nel tempo: lungo le catene la finestra successiva resta nello stesso sotto-mercato solo 46% (caso 39%); c1 = stato con i1 molto attivo (i1 cambia prezzo 17% delle righe contro ~3%). Spiega i 4 fallimenti "solo c1" sul sito.
- Prezzi relativi: nessun livello assoluto, non ordinabili nel tempo.
- Posizione nella sequenza irrilevante (tasso eventi, |y|, quota valutate piatti ±5%).
- Periodo riconoscibile per sequenza (AUC .98–.99; c2 .94), guidato dai livelli dei volumi i0; validazione dentro la mappa del train.
- Composizione train→valid: t.125 12→21%, t.241 12→19%, c2 9→18%; t.469 33→23%, c0 24→13%. c0/c1 in valid: più cambi quota, |y| più piccolo.
- Prevedibilità per sequenza: tick piccoli più attività = più prevedibile (ρ +.14…+.39); tick grande nessun descrittore (|ρ| ≤ .25).
- Quota righe valutate: t.469 2,9%, t.241 7,3%, t.125 11,8%, c0/c2 9,2%, c1 15,9%. Attività a raffiche (Fano 7,5–15,6).
- CCA i0↔i1 debole (≤ .21 piccoli, ≤ .06 grande; anticipo i1 ≤ .07).
