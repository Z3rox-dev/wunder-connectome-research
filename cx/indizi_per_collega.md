# Indizi per la Wunder Alfa Connectome Challenge

Questi non sono istruzioni: sono fatti verificati sui dati e sul sito, ognuno con l'ordine di grandezza osservato. Servono a dare all'LLM le domande giuste da porsi e a fargli evitare le strade che non portano a niente.

## A. Capire il problema prima di modellare

1. **Struttura dei target.** t0 e t1 cambiano solo quando cambia la quotazione dello strumento i0. Nel "tempo-evento" sono quindi costanti a tratti. Domanda da farsi: quale evento nei dati segnala un cambio di quotazione, e cosa si può sapere di un tratto prima che finisca?
2. **La metrica pesa per |y|.** Le righe con movimenti grandi decidono tutto. Domanda: qual è la previsione ottimale quando la perdita pesa le righe per |y|? (Non è la semplice media condizionata.)
3. **Ci sono 4 regimi di tick, riconoscibili dalle prime ~100 righe.** Uno dei quattro (il tick più grande) vale da solo quasi metà della metrica ed è molto più difficile degli altri (correlazione ~0.43 contro 0.73–0.82). Analizzare e valutare sempre per regime, non solo in media.
4. **Le righe valutate sono nascoste** (circa il 9–10%), ma bisogna prevedere OGNI riga dalla 99 in poi, entro 60 minuti su 1 vCPU. Il budget è circa 90 µs per riga in tutto: conta il costo dell'inferenza su CPU, non la grandezza del modello. Il tempo misurato sul sito oscilla di ±20%: conviene restare larghi.
5. **Il valid viene dopo il train nel tempo**, con una distribuzione molto diversa (un classificatore li distingue con AUC ~0.98). Il test si comporta come il valid. Regola pratica osservata: punteggio sul sito ≈ punteggio sul valid − 0.03.

## B. Come sono stati costruiti i dati (la leva più sottovalutata)

6. **Le feature non sono grezze.** Ogni blocco (prezzi, volumi, scambi) nasce da quantità intere (lotti, distanze di prezzo in mezzi tick), più la loro differenza di una riga. Le quantità sono poi ruotate da una matrice ortogonale e infine gaussianizzate con una trasformazione a quantili, **diversa per regime**. Chiedere all'LLM di verificare questa ipotesi sui dati: cercare le combinazioni lineari che dopo l'inversione della mappa danno valori interi. Il criterio di successo è l'integralità dei valori decodificati.
7. Invertire questa catena e dare al modello le quantità "vere" è stato il guadagno più grande dopo la ricetta di base, soprattutto sui tick piccoli (+0.002–0.004 per modello, circa +0.001 sul sito). È un approccio diverso dal feature engineering classico.
8. Il blocco dei prezzi codifica le distanze dei livelli del libro dal mid, ordinate per rango, più il cambio del mid. i1 usa la stessa codifica di i0, e i due strumenti si muovono insieme sui tick piccoli (con i1 un po' in anticipo). Un modello ricorrente lo impara da solo, quindi non servono feature lead-lag esplicite.

## C. Ricetta: le leve che hanno funzionato (in ordine di peso)

9. **Cella ricorrente lineare / gated semplice** (stile minGRU, LRU, RG-LRU) al posto di GRU/LSTM: migliore e molto più economica in inferenza. Bastano modelli piccoli (stato ~128–192, 2 strati). Modelli più grandi o più profondi non migliorano.
10. **Testa di uscita categoriale** (target discretizzato in bin), letta in modo coerente con il peso |y| della metrica: circa +0.003.
11. **Arresto anticipato.** I modelli che imparano dalle etichette memorizzano il rumore presto: ~8 epoche battono ~14 di quasi +0.009 su un singolo modello.
12. **Ensemble → distillazione.** Si allena un ensemble di più semi e famiglie (il "maestro"), poi si distillano 1–3 modelli piccoli (gli "studenti") sulle sue previsioni. Così si ottiene la qualità dell'ensemble al costo di inferenza di un modello: circa +0.011. La qualità finale la decide il maestro, non lo studente.
13. **Allenare anche sul valid** (ripetuto ~3 volte) per i modelli finali: circa +0.001 sul sito, perché il valid è più vicino nel tempo al test.
14. **Modelli separati per regime** (con instradamento deciso dalle prime righe): il tick grande trae beneficio da celle con memoria lunga, i tick piccoli no.
15. **Inferenza in un kernel C/numpy scritto a mano** (fp16 o int8 con scala per riga) invece di PyTorch: permette 2–5 modelli nel budget di tempo.

## D. Trappole che costano punti

16. **I lunghi tratti senza cambio di quotazione** (centinaia o migliaia di righe) pesano molto più nel test che nel valid. Un modello che "deriva" in quei tratti perde sul sito molto più di quanto si veda in locale. Valutare sempre anche per celle di "righe dall'ultimo cambio di quotazione" (<300, 300–999, ≥1000).
17. **Coerenza numerica tra training e inferenza.** Se si allena in bf16/fp16 e si fa inferenza in fp32 (o il contrario), le porte delle celle ricorrenti possono saturare in modo diverso. Nei tratti lunghi l'errore si accumula: una sola correzione di questo tipo ha valso +0.0026 sul sito. Inoltre il training usa probabilmente gli array fp16, mentre il sito passa float32: qualsiasi soglia rigida (per esempio "è cambiata la riga?") va calcolata sugli stessi valori arrotondati in entrambi i casi.
18. **Rumore.** Tra semi la differenza è di ±0.001 (molto di più sul tick grande). Guadagni locali sotto ~0.001 non si trasferiscono in modo affidabile: confrontare sempre a coppie su ≥3–4 semi.
19. **Cambiare solo i target degli studenti** (maestri più sofisticati, mix di maestri, augmentation che cambia solo le etichette) non ha MAI spostato il punteggio sul sito. Si sono trasferite solo le modifiche al modello che viene davvero eseguito: ingressi, architettura, numerica.
20. **Vietato**: adattarsi online usando informazioni di altre sequenze del test. Lo stato va azzerato a ogni sequenza.

## E. Strade chiuse (risparmiare tempo)

- Transformer; GRU/LSTM più larghi; modelli grandi in generale.
- Feature finanziarie a mano (OFI, flussi, EMA lente, z-score, imbalance): il modello ricorrente le ricava già da solo.
- Post-processing: smoothing, ricalibrazione, "holding" della previsione (molto negativo). Il "tremolio" della previsione contiene informazione.
- Stacker GBM/LightGBM sopra la rete, kNN: nessun segnale residuo.
- Augmentation (rumore, mixup, finestre casuali, scambio bid/ask, time-warp): nulla o negativa sul sito.
- Ottimizzatori esotici (Lion, schedule-free), SWA, pesi per dominio o per recency, curriculum, pruning dei dati.
- Fine-tune SOLO sul valid con le etichette: molto negativo (−0.011 sul sito).

## Percorso indicativo verso ~0.670

baseline GRU (~0.62 sul valid) → cella lineare + testa categoriale + arresto anticipato → ensemble + distillazione → train+valid → modelli per regime + kernel veloce → decodifica della catena di generazione delle feature (B) → numerica coerente nei tratti lunghi (D17).
