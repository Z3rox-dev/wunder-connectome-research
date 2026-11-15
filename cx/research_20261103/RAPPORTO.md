# Alfa Connectome — verifica del brief e ricerca riproducibile

3 novembre 2026. Esito: **nessun miglioramento verso 0,675 sul leaderboard dimostrato**. La calibrazione riproduce un piccolo beneficio su due ensemble di ricerca; l'adattamento con presunte etichette a 10/100 passi non ha una base osservabile verificata; il vantaggio del teacher G2 non è statisticamente chiaro. L'audit individua soprattutto errori nel brief e limiti della verifica fuori campione.

Nessun nuovo noleggio Vast, nessun invio alla competizione, nessuna modifica ai modelli o alle submission esistenti. Il limite autorizzato dall'utente per eventuali nuovi noleggi è **0,50 € all'ora**. Il costo dei nuovi noleggi avviati da questa ricerca è zero; questo non comprende il costo dell'istanza già accesa. Gli esperimenti qui aggiunti usano CPU e artefatti locali.

**Contratto effettivo.** I dati, il codice locale e le [specifiche ufficiali](https://wundernn.io/connectome/docs/data_overview) concordano sulle seguenti correzioni:

| Aspetto | Verificato |
|---|---|
| Train / Valid | 10.607 / 1.873 sequenze, ciascuna da 20.000 righe |
| Test | 1.970 sequenze, 39.400.000 righe; [FAQ ufficiale](https://wundernn.io/connectome/docs/faq) |
| 112 feature | Due strumenti, ciascuno con 52 colonne, più 8 feature aggiuntive |
| Prezzi | Indici anonimizzati; non assumere che la posizione identifichi il miglior prezzo |
| Target | Indicatori anonimi, definizione esatta non pubblicata |
| Metrica | Clip di target **e** predizioni a ±2; peso `abs(target_clippato)`; correlazione globale per target e media dei due |
| Maschera | `valid_m`: `(1873,20000)` bool; `train_pm`: `(10607,20000)` float16, pesi stimati dalla pipeline |
| V1 / V2 | 936 / 937 sequenze da permutazione `RandomState(0)`, non divisione cronologica |
| Regimi in Valid | r0=398, r1=347, r2=431, r3=697; lato B=37,21% |

Gli ID delle sequenze non esprimono un ordinamento temporale. V2 è già stata consultata molte volte nel progetto: una nuova procedura che non ne usa le etichette per il fit non la rende un holdout finale mai visto.

**1. Calibrazione causale.** Dodici opzioni fissate nel codice sono state confrontate su una divisione interna di V1 (624 fit, 312 selezione). La scelta è stata riaddestrata sull'intera V1, poi valutata su V2. Le feature usano il warm-up di 99 righe e medie esponenziali causali dell'attività; stato azzerato per sequenza. Nessuna maschera o etichetta entra nel trasformatore di inferenza.

| Ensemble di ricerca | V2 originale | V2 calibrata | Differenza | IC 95% della differenza |
|---|---:|---:|---:|---:|
| LE8T, 4 modelli | 0,69007618 | 0,69041969 | +0,00034350 | [+0,00003650; +0,00067687] |
| STETT, 2 studenti | 0,68966199 | 0,69002813 | +0,00036614 | [+0,00009564; +0,00066236] |

La selezione sceglie attività con ridge λ=1 in entrambi i casi. La semplice trasformazione affine per regime, fissata come riferimento, guadagna rispettivamente +0,00038133 e +0,00036984: **nessuna evidenza che la componente dinamica aggiunga valore**. Le 2.000 repliche bootstrap ricampionano sequenze intere, preservando la dipendenza tra righe. Gli intervalli sono condizionati alla selezione effettuata su V1 e non correggono la selezione storica del progetto su V2. Il codice delle ricette documenta modelli senza fit su V2; mancano i log originali di alcuni LE8T, quindi la provenienza non è una certificazione completa.

Parametri V1 e trasformatore causale sono esportati per ricerca, **non promossi su RT72/RT73**. La verifica del trasformatore copre parità batch/streaming, reset e metrica ufficiale. Dettagli: [calibration/REPORT.md](calibration/REPORT.md), [risultati](calibration/results.json), [studenti](calibration/student/results.json), [trasformatore](calibration/causal_transform.py).

**2. Etichette osservabili e adattamento online.** L'audit usa 128 sequenze Train, 96 V1 e 128 V2. Su V2, tutti i 444.252 cambi del vettore target coincidono con eventi `a6`. Esistono righe con tutte le 52 colonne dello strumento i0 costanti per le successive 10 o 100 righe e target nonzero; due controesempi sono stati verificati nei parquet originali float32. Un decoder affine delle differenze future dei 22 prezzi, fit su Train e regolarizzazione scelta su V1, ottiene su V2 correlazioni soltanto 0,14674/0,12455 a H10 e 0,26684/0,22227 a H100.

Questo esclude l'uso ingenuo di `y[t-10]` come etichetta disponibile. Non dimostra l'impossibilità di ogni futuro decoder non lineare. Il decoder diagnostico legge il futuro per verificare la ricostruzione retrospettiva, quindi non è una previsione deployabile. Il precedente +0,016 con vere etichette ritardate era già documentato come fuga di informazione. Nessun adattatore RLS/Kalman è stato introdotto. [Rapporto e verifiche](online/README.md).

**3. Lato B e 4. Teacher G3.** La ricomputazione della metrica sugli artefatti attuali non riproduce lo 0,72770 OOF del brief. Usando A su r0–r2 e B su r3, il teacher precedente vale 0,695825 su tutta Valid contro 0,695859 per G2. Su V2:

| Confronto | Prima | G2 | Differenza | IC 95% |
|---|---:|---:|---:|---:|
| Ensemble con instradamento A/B | 0,693033 | 0,693222 | +0,000189 | [−0,000250; +0,000579] |
| Solo r3 | 0,434964 | 0,434628 | −0,000336 | [−0,001593; +0,000863] |

Questi sono confronti tra array salvati, con provenienza OOF ancora soggetta ai limiti sotto. Non costituiscono evidenza di un salto su r3 o di un teacher migliore. Il registro storico documenta già numerosi tentativi su memoria, eventi, drift, TCN/LRU e feature microstrutturali. Non sono stati riavviati addestramenti costosi per ripetere quei tentativi. [Audit teacher e architetture](architecture/REPORT.md).

**5. Tempo CPU.** [audit_contract.py](audit_contract.py) confronta RT52 e RT72_SUPER su otto sequenze float32 complete, due per regime, con due passaggi in ordine opposto e un solo core. I valori precisi e gli hash dei sorgenti, pesi e libreria C sono in [contract_results.json](contract_results.json). L'ordine di grandezza misurato è circa **56 µs/riga RT52 e 63 µs/riga RT72**. Il test include callback e controlli di forma/copia, esclude lettura parquet e avvio, e usa l'hardware locale: non garantisce i 60 minuti sul server.

Entrambi passano: nessun output durante warm-up; due output finiti; reset A→B→A; output identici riordinando le sequenze; input campionati immutati; parità della metrica tra aggregatore ufficiale, concatenazione diretta e `common.score` entro 1e−12. La parità della metrica non certifica tutti i readout C contro PyTorch.

I sei modelli del pacchetto sono instradati: dopo il warm-up ne lavorano tre per riga. Aggiungerne uno al lato A o B aumenta circa di un terzo il lavoro di quel lato, non di un sesto il totale. Non è stato dimostrato un margine sicuro per un quarto modello. Il progetto documenta anche timeout e variabilità del server.

**6. Provenienza e validazione.** Sono distinti tre problemi:

- `upgrade_sk3_reg.py` usa tutta Valid per la testa A e tutta la parte r3 di Valid per B: un punteggio successivo su V2 è in campione, anche se i target di distillazione si chiamano `*_oof`.
- `build_tchg2.py` salva separatamente `valid_tchG2{A,B}_oof.npy`, ma sovrascrive `valid_tchE8ARTK.npy` e `valid_tchLTARTK.npy` con una miscela contenente il 35% di modelli allenati su tutta Valid. Sono target di produzione, inadatti a certificare OOS su Valid.
- Anche una pseudo-etichetta V1 fuori campione per la propria riga può provenire da un teacher allenato su V2. Uno studente che la usa dipende allora indirettamente da V2. Per verificare Train+V1→V2, **tutti gli antenati** dei target Train/V1 devono escludere V2, comprese selezione, tabelle di decodifica e calibrazione.

[validate_lineage.py](validate_lineage.py) verifica ricorsivamente questi vincoli su un manifesto dichiarativo: otto controlli automatici coprono dipendenza diretta, indiretta, selezione, dati mancanti, cicli e causalità del predittore. Rifiuta storie incomplete. Non ricostruisce né certifica una storia non registrata: i checkpoint attuali non salvano argomenti completi e hash dei teacher.

**Decisione tecnica.** Conservare la calibrazione come piccolo risultato riproducibile, senza attribuirle un incremento sul leaderboard. Prima di un G3 o di un nuovo upgrade, generare target specifici per il fold esterno con l'intera discendenza esclusa, fissare le scelte su split interni e usare confronti accoppiati per sequenza. Un teacher bidirezionale può essere studiato come supervisione privilegiata, ma il suo score con accesso al futuro non è confrontabile con una submission causale. L'obiettivo 0,675 resta non raggiunto e non verificato.

Comandi principali:

```bash
/venv/main/bin/python /workspace/cx/research_20261103/audit_contract.py
/venv/main/bin/python /workspace/cx/research_20261103/validate_lineage.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python /workspace/cx/research_20261103/calibration/run_calibration.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python /workspace/cx/research_20261103/calibration/run_calibration.py --ensemble student
```

Gli script leggono dati e cache del workspace: per riprodurli dopo la perdita dell'istanza occorrono anche quei file. Le prove non hanno avviato nuovi servizi o processi di training persistenti.
