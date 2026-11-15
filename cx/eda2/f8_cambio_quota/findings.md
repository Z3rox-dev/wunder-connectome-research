# Fase 8 — Il cambio di quota di i0 (2026-11-01)
Base: righe valutate di tutta la validazione (3,53M), modello = media 8 LE8T solo-train (forensic_base, .6933), percorso bid/ask ricostruito senza etichette (f5_regola/path.py).
Tabelle: rows.npy (righe valutate, 38 colonne, vedi build.py RN), events.npy (6,5M eventi). Cancellabili (~0,9 GB).

## 1. Tassonomia e legame con le etichette (tax.py, dir.py)
- [NUOVO] La DIREZIONE dell'etichetta (segno di t0−t1) coincide con la direzione del PROSSIMO cambio di quota sul 97,4% del peso nel tick grande, 94,6% .469, 92,1% .241, 86,3% .125.
- Il prossimo cambio decide il segno, NON l'ampiezza: a parità di transizione (es. tick grande s=1, prossimo (0,+1), 43% del peso) l'etichetta è tocco (0,−1) 35%, corsa (1,−3) 33%, (2,−3) 17%. Purezza pesata dell'etichetta dato il prossimo cambio: .35 tick grande, .32 .469, .15 .241, .09 .125.
- Transizioni più pesanti nel tick grande (spread 1): ask +1 (43%), bid −1 (38%), entrambi ±1 (16%); spread 2 → 2%.
- AUC del modello sulla direzione del prossimo cambio, per righe al prossimo cambio: tick grande 0–5 righe .999, 5–20 .981, 20–100 .739, 100–500 .587, >500 .555 (peso 22/20/30/24/4%). Piccoli: stesso schema (.125: .88/.91/.77/.62).

## 2. Regola delle corse (runrule*.py, zzth.py)
- [NUOVO] Tick grande: il guadagno del lato vincente k = picco del bid (o minimo dell'ask) prima del PRIMO ritracciamento di 1 tick (zigzag a 1 tick), coerente col 93% delle etichette al rialzo; il 7% di eccezioni sono movimenti in 1–2 righe (probabile rumore della ricostruzione/eco). Il perdente nelle corse è fermato a 2 tick (−(s+2)), nei tocchi vale −s.
- Tick piccoli: la ricostruzione del percorso deriva (direzione decodificata 83–95%, salti di più tick) → regola non verificabile così (zigzag a 1 tick viola 55% .125, 35% .241, 21% .469). Non chiusa.

## 3. Processo di arrivo: gara tra code e attesa (race.py)
- [NUOVO] Tick grande, spread 1: coda ask piccola → prossimo cambio SU ~.90 e arriva presto (mediana 3–5 righe); coda bid piccola con ask grande → GIÙ ~.90; ENTRAMBE le code grandi → P(su) .52–.56 e attesa lunga (mediana 100–150 righe). Le attese lunghe sono proprio i momenti con code piene su entrambi i lati: lì la direzione è una moneta.
- Rischio del prossimo cambio: età 0–5 righe e coda minima piccola → 94% entro 20 righe; età >100 e code grandi → 10%.
- Tick .125: gara più morbida (P(su) .31–.80 sulla griglia), attese brevi (mediana 6–40 righe).

## 4. Classificatore dedicato del prossimo cambio contro il modello (clf.py, blend*.py)
- LightGBM per regime, 27 feature causali (code, svuotamento dall'ultimo evento, velocità 16/64 righe, righe dall'ultimo cambio di ciascuna coda, trade, momento, a0–a7, attività i1), stima su una metà, verifica sull'altra.
- Solo feature: PEGGIO del modello in quasi tutte le fasce (tick grande attese 20–100 .710 contro .739; .125 età >200 .668 contro .859). Con l'uscita del modello come feature: meglio solo dove la direzione è già quasi nota (età 0–20), peggio o pari nelle attese lunghe (oltre 100 righe .592/.583, .547/.550, .622/.651).
- Miscela fuori campione (scala per regime preservata, peso stimato sull'altra metà): globale +.00077 su una metà, +.00010 sull'altra (media ~+.0004; tick piccoli coerenti +.00005–.00012 ciascuno, tick grande +.0005/−.0001). Stessa taglia dei correttori già chiusi (+.0003), e in produzione (studenti più forti, passo F su valid) sarebbe minore.

## Verdetto
Il cambio di quota spiega il SEGNO dell'etichetta quasi del tutto, e il modello lo prevede già al massimo quando il cambio è vicino. Il limite sta nelle attese lunghe con code piene da entrambi i lati: nessuna feature causale (gara, velocità, trade, i1) separa la direzione meglio del modello. Nessun vantaggio misurato oltre +.0004 (rumore). Un bersaglio ausiliario "prossimo cambio" non è giustificato: il modello già codifica quella informazione dove esiste (aux su etichette i1, Hydra, SSL già nulli).
