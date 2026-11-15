# Calibrazione causale — verifica del 3 novembre 2026

La calibrazione dà un piccolo guadagno, circa **+0,00035**, ma l'attività causale non aggiunge un miglioramento misurabile rispetto alla semplice trasformazione affine per regime. Non emerge la svolta da +0,00646 richiesta dal brief; nessuna modifica ai pacchetti di produzione.

| Base train-only | V2 base | V2 calibrazione selezionata | Delta | IC95% bootstrap per sequenza |
|---|---:|---:|---:|---:|
| LE8T, semi 300/400/500/600 | 0,69007618 | 0,69041969 | +0,00034350 | [+0,00003650; +0,00067687] |
| STETT, semi 96/197 | 0,68966199 | 0,69002813 | +0,00036614 | [+0,00009564; +0,00066236] |

Il controllo affine per regime, dichiarato a priori, ottiene rispettivamente +0,00038133 e +0,00036984. Il vantaggio della calibrazione con attività rispetto all'affine è **−0,00003783** (IC95% [−0,00022021; +0,00012245]) sui membri-etichetta e **−0,00000369** (IC95% [−0,00019598; +0,00017010]) sugli studenti. Non scegliere una variante di produzione in base a queste differenze.

## Protocollo e metrica

- Dati reali: 1.873 sequenze validation da 20.000 righe; 3.528.273 righe selezionate da `valid_m`, escluso warm-up 0..98.
- Metrica uguale allo scorer locale: clip **sia y sia p a ±2**, peso `abs(clipped y)`, Pearson globale concatenato, media dei due target. Non la formula ±5 del brief.
- Split identico a `common.splits()`: RandomState(0), consuma permutation(10607), poi permutation(1873); V1=936 e V2=937 sequenze casuali. **Non è un taglio temporale.**
- V1 ulteriormente divisa con RandomState(731): 624 sequenze di fit interno e 312 di selezione. Nessuna scelta della presente ricerca usa V2.
- 12 candidati prefissati: identità, sola scala per regime, affine per regime; warm-up, attività, o entrambe, ciascuna con ridge λ∈{0,01;0,1;1}.
- Scelta per entrambi: **attività, λ=1**. Penalità 0,1 sulle due componenti affine e 1 sulle interazioni di attività. Prior = trasformazione identità. Rifit dei soli parametri scelti su V1 intera; poi unica valutazione di tale scelta su V2.
- Correzione per ciascun regime/target: `q = β0*p + β1 + p*(βattività @ z)`. Quattro feature: `log1p(EMA256(mean(abs(Δx[0:22]))))`, analoga su `x[52:74]`, EMA256 e EMA2048 dell'indicatore `x[110]<−5`. Standardizzazione e coefficienti stimati solo su V1; z limitato a ±5. EMA inizializzate a zero e azzerate a ogni sequenza.
- Regime stimato dal classificatore già esistente usando solo le prime 99 righe. Accuracy effettiva validation **99,8932%** (2 errori su 1873), non >99,9% del brief.

## Provenienza e limiti dell'inferenza

I cache `q_LE8T_s*.npz` sono descritti da `queue_xfer.sh`, `job_fv.sh` e altri script come membri-etichetta train-only (`--vrep 0`, KD=0). I checkpoint sono scelti su V1 (`train.py`, salvataggio best), mai sul punteggio V2. I log originali dei quattro training remoti non sono disponibili localmente; la provenienza è ricostruita da script e registri, non da manifest immutabili.

Per STETT, `job_ett.sh` usa `--vrep 0` e `/dev/shm/train_tchETT.npy`. Il teacher ETT è la media di LE8T s300/400/500/600 e LE8TF2 s900/1000; `job_rb5m.sh` imposta LE8TF2 con `--vrep 0`, mentre `queue_lab.sh` usa KD=0. Nessun teacher E8A, R2 o teacher cross-fit Train+V2 entra in questa genealogia. `train_pm` è prodotto dal modello della maschera allenato su V1 (`maskmodel.py`).

V2 è già stata consultata molte volte nella ricerca storica del progetto: questa verifica esclude V2 dal fit dei nuovi parametri, ma **non è un holdout finale intatto**, né un test temporale, né una prova sul leaderboard. Anche le predizioni del modello base su V1 partecipavano alla scelta del suo checkpoint. Gli IC bootstrap (2000 ricampionamenti accoppiati di intere sequenze) sono **condizionati alla scelta congelata effettuata su V1**: non includono la variabilità del training o della selezione, la dipendenza fra sequenze, lo shift al test, né una protezione per tutti i test storici. La seconda famiglia è una verifica di trasferimento aggiunta dopo il primo screen, non un esperimento preregistrato indipendente.

Il guadagno è coerente con `LIBRO_NERO.md` (31 ottobre, 1 novembre): calibrazione già quasi ottima. L'ultimo passo F di produzione usa tutta valid e può già riassorbire questa correzione: i parametri qui non vanno applicati automaticamente a RT72/73.

## Artefatti e riproduzione

- `run_calibration.py`: screen riproducibile CPU; `--ensemble student` ripete sugli studenti.
- `results.json` e `student/results.json`: tutti i candidati interni, punteggi, parametri, IC e dettagli per regime.
- `parameters_v1.json` e `student/parameters_v1.json`: export dei parametri allenati solo su V1, marcati **research_only_not_production**.
- `causal_transform.py`: riferimento streaming NumPy. Chiamare `update(state, prediction)` anche durante il warm-up e `reset()` a ogni nuova sequenza. Non accetta etichette o maschere. Non ottimizzato o validato per il budget runtime della submission.
- `split_and_bootstrap.npz`, `sequence_moments.npz` (e analoghi in `student/`): split e momenti sufficienti globali per audit e bootstrap.
- `verify_reference.py`: verifica confronto con scorer ufficiale, equivalenza stream/batch e reset. Risultato: errore metrica 1,73e−17, errore stream/batch **0**, replay del prefisso dopo reset identico. Verifica su tre sequenze, 500 righe, entrambe le famiglie, con input float16 convertiti a float32 come nei cache. La precisione del dataset reale di submission va ricontrollata prima di eventuale porting.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python run_calibration.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python run_calibration.py --ensemble student
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python verify_reference.py
```

Nessun noleggio, nessun job GPU, nessuna modifica ai dati, cache, checkpoint o submission esistenti.
