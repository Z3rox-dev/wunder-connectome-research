# Audit indipendente, 9 novembre 2026

## Risultato principale: descrizione errata dei pesi di addestramento

La produzione usa `data/train_pm.npy`, generato da `maskmodel.py`: GRU **causale**,
128 unità, uno strato, 136.065 parametri, senza etichette in ingresso. Non usa la
BiGRU di `maskmodel2.py` descritta nel brief e nelle ultime voci del LIBRO_NERO.

Prove indipendenti:

- `maskmodel.py` salva proprio `train_pm.npy` e `runs/mask.pt`.
- Configurazione del checkpoint verificata; ricostruzione di due sequenze di
  5.000 righe: correlazione 0,999974 con il file, MAE 0,000697. Il batch diverso
  in bf16 impedisce uguaglianza bit a bit.
- `valid_pm_fromv2.npy` è la previsione della stessa GRU causale allenata su V2:
  correlazione ricostruita 0,999959, MAE 0,000648.
- `maskmodel2.py` salvava due file distinti, `train_pm_nc_y.npy` e
  `train_pm_nc_n.npy`, eliminati il 29 ottobre (PLAN, voce cleanup).
- Nei 1.340 header di training disponibili: 1.317 usano `data/train_pm.npy`,
  23 nessun peso; nessuno usa i due file non causali. Non è prova che un test
  non sia mai esistito altrove, ma non vi è un test documentato con tali pesi.
- Il confronto del 18 ottobre `queue_mask.sh` tra maschera vera e predetta usa
  studenti con KD 30, non membri etichetta moderni.

Il nome `pm_bi_prod` in `handoff/forensic/p_select2.py` è quindi fuorviante.
La precedente chiusura basata su “la produzione sfrutta già il futuro” non è
supportata dagli artefatti effettivi.

## Test nuovo, strettamente separato per sequenze

`selection_probe.py` congela `mask.pt` (allenato su V1), allena un correttore
logistico LightGBM su 384 sequenze V1 e lo valuta su 200 sequenze V2. Le righe
sono campionate ogni 16 passi, a partire da 99. I parametri sono fissati a 150
alberi, 15 foglie, learning rate 0,04; non sono stati ottimizzati su V2.

Il modello base della maschera è in campione su V1 e fuori campione su V2.
Questo può rendere conservativa la calibrazione del correttore; nessuna etichetta
della maschera V2 entra però nei parametri. Le restanti 737 sequenze V2 rimangono
disponibili per una verifica ulteriore dei membri.

| Pesi previsti | AUC V2 | Logloss V2 | Brier V2 |
|---|---:|---:|---:|
| GRU causale originale | 0,933486 | 0,166442 | 0,049079 |
| + C: descrittori causali | 0,933725 | 0,166437 | 0,049139 |
| + C e Y: etichette | 0,934195 | 0,165885 | 0,048980 |
| + C e F: descrittori futuri | 0,936816 | 0,162730 | 0,048049 |
| + C, Y e F | **0,937206** | **0,162256** | **0,047906** |

Bootstrap di 5.000 ricampionamenti di **sequenze**: differenza di logloss
CYF − base = −0,004186, IC 95% [−0,004905; −0,003474]; 91,5% delle sequenze
migliorano. Il miglioramento riguarda tutti e quattro i regimi. File completi:
`selection_metrics.json`, `selection_uncertainty.json`.

Questi numeri dimostrano informazione aggiuntiva per la **selezione delle righe**,
non ancora un guadagno nella metrica della challenge.

Il meccanismo è diverso da una modifica del peso minimo: un peso puramente
causale p(M=1|H), condizionando sull'intera storia H, si cancella nel rapporto
che definisce la media condizionale. Un peso p(M=1|H,Y,F) può invece ricostruire
la distribuzione degli esiti nelle righe selezionate quando la selezione dipende
dal futuro. Y e F sono usati esclusivamente per pesi del training; non sono
ingressi del modello di previsione in valutazione.

Generazione e test sono separati: il nuovo file è
`handoff/nov09_eval/train_pm_cyf.npy`; l'originale non viene sovrascritto.
`run_mask.py` esegue quattro semi LE8T (300, 400, 500, 600) con una sola corsia
GPU e nessun altro cambio di ricetta, sotto supervisor `cx_nov09_mask`.
La generazione scrive prima `.partial`, poi rinomina e salva configurazione,
split e hash delle fonti. Il runner verifica PID, identità del processo,
progressi, codice d'uscita e presenza effettiva dei checkpoint.

## Metrica e allineamento dati

Controllo su otto sequenze distribuite nella validazione, comprese le due con
regime classificato male: `common.wcorr_np`, scorer ufficiale in memoria e
`GlobalAccumulator` coincidono entro 2,22e-16. Target e maschere coincidono
esattamente con il parquet ufficiale; tutte le 112 feature coincidono dopo
l'arrotondamento fp16 previsto. Risultati in `metric_audit.json`.

L'ispezione del callback RT80 non mostra carry di stato tra sequenze: `_start`
azzera entrambi gli engine e le statistiche del router. Il cambio del readout
per regime avviene durante il warm-up e non retroagisce sullo stato ricorrente.
Non è stato necessario modificare il pacchetto.
