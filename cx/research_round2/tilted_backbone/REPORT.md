# Pilot end-to-end: cross-entropy inclinata per target

**Esperimento eseguito: nessun segnale positivo rispetto al controllo minGRU.** Il corpo del modello è stato addestrato da zero con la nuova perdita, non soltanto il readout congelato. Sono stati riusati esattamente i 1.024 esempi train, le 192 sequenze V1, il seme 61103, l'architettura, i batch, le 3 epoche e il calendario del controllo già eseguito dal coordinatore. Nessun teacher KD, nessuna lettura di V2.

| Epoca | CE ordinaria | CE inclinata | Δ |
|---|---:|---:|---:|
| 1 | .635412 | .630194 | −.005218 |
| 2 | .669353 | .668732 | −.000621 |
| 3 | .673345 | .672896 | −.000449 |

La migliore epoca V1 è la terza per entrambi. Differenza finale **−0,000449**, IC95% bootstrap appaiato sulle 192 sequenze **[−0,004087,+0,002784]**. Il regime r3 passa **.410208→.408788**; r0/r1/r2 cambiano rispettivamente −.000385/−.001402/+.000185. L'intervallo è descrittivo: V1 è anche il set che sceglie il checkpoint, e non c'è conferma su V2. Il piccolo pilot a un seme non esclude un risultato diverso con altri budget o ricette; non offre però una ragione empirica per promuovere questa modifica.

## Modifica verificata

Nel decoder precedente, con `p=softmax(z)`, la previsione è `N/(D+eps)`, dove `N=Σ p*m1`, `D=Σ p*m0`, `eps=1e-4`. Il nuovo problema categoriale apprende direttamente la distribuzione inclinata dalla metrica:

```
q_init = softmax(z + log(m0 + eps))
c = m1 / (m0 + eps)
y_hat = sum(q * c)
CE_tilted = sum_k sum_i(rr_i * abs(y_ik) * CE_ik) / sum_i(rr_i * abs(y_ik))
```

I target sono prima clippati a ±2; ogni target ha il proprio peso `|y_k|` e la propria normalizzazione. I target zero hanno peso CE zero. Le perdite Pearson e MSE restano quelle del controllo. Le tabelle `m1,m0` sono stimate sugli stessi dati train del controllo.

Per usare il `Net` esistente senza modificarlo: si aggiunge `log(m0+eps)` al bias iniziale dei logit, si impostano i buffer decoder a `m0=1` e `m1=c*(1+eps)`. Il fattore finale compensa il denominatore `1+eps` che il decoder comune conserva. La predizione iniziale coincide così con quella del controllo, anziché applicare due volte il tilt.

Verifiche completate:

- identità algebrica in float64: errore massimo **8,88e-16**;
- intera rete causale in float32 su due prefissi reali di 2.000 righe: errore massimo **2,38e-7**;
- indici train/V1, batchsize, epoche, configurazione e `dscale` identici al controllo;
- tutti i loss e i tensori salvati finiti; decoder `m0` unitario e centri conformi alla formula.

Una limitazione dell'isolamento del meccanismo: AdamW applica il decadimento anche ai bias nelle nuove coordinate dei logit, comprensivi dell'offset iniziale. Il pilot confronta quindi le due ricette operative; non dimostra che ogni differenza provenga esclusivamente dai gradienti del corpo. Sono inoltre riusati gli stessi encoder Unmix e il modello della maschera del controllo.

## Artefatti

- `train_tilted.py`: trainer isolato, derivato da `research_round2/delta/train_pilot.py`; nessun sorgente originale modificato.
- `tilted_n1024_s61103/best.pt` e `last.pt`: modello effettivamente addestrato, 449.390 parametri.
- `comparison.json`: confronto per epoca/regime, 2.000 bootstrap appaiati, hash del codice.
- `verification.json` e `tilted_n1024_s61103/initialization_check.json`: controlli matematici e degli artefatti.
- `train.log`: esecuzione completa, **100,8 secondi** di training e valutazioni.

Riproduzione:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_NT=1 \
 /venv/main/bin/python /workspace/cx/research_round2/tilted_backbone/train_tilted.py \
 --kind mingru --nseq 1024 --epochs 3 --seed 61103 --v1-count 192
/venv/main/bin/python /workspace/cx/research_round2/tilted_backbone/compare.py
```

La cartella contiene soltanto script e checkpoint del pilot. Allocatore GPU limitato al 12% della 4090, nessun noleggio aggiuntivo, nessuna modifica di produzione. Questa prova end-to-end e il test separato sulle teste congelate non mostrano un guadagno della cross-entropy inclinata nella ricetta esaminata.
