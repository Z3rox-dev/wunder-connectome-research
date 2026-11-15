# Alfa Connectome — risultati della nuova ricerca

**3 novembre 2026. Sono stati eseguiti sei nuovi addestramenti dei backbone e nuovi esperimenti su ensemble, decoder e teste. Non è emerso un miglioramento sufficientemente robusto da promuovere nella submission.** I piccoli guadagni locali non dimostrano il salto di leaderboard da 0,66854 a 0,675+. Codice, pesi effettivamente addestrati, protocolli e risultati sono salvati in questa cartella.

È stata usata la RTX 4090 già disponibile: **zero nuovi noleggi Vast**. Questo non significa che l'istanza esistente sia gratuita. Il limite autorizzato per eventuali noleggi resta 0,50 €/ora.

## Risultati che guidano la decisione

Ogni delta della tabella usa il proprio controllo indicato: **non si sommano** guadagni ottenuti con modelli o basi diverse. I punteggi V2 usano tutte le 937 sequenze e la metrica locale ufficiale.

| Esperimento nuovo | Controllo | Candidato | Differenza | Decisione |
|---|---:|---:|---:|---|
| Ensemble condizionato da confidenza/disaccordo | Statico forte 0,69077717 | 0,69106080 | +0,00028362 | Non confermato sul train hold400 |
| Aggiunta di Gated DeltaNet al 2,5% | Statico forte 0,69077717 | 0,69084150 | +0,00006432 | Non confermata sul train hold400 |
| Testa congiunta sparsa per r3 | Testa indipendente equivalente 0,68652369 | 0,68629593 | −0,00022776 | Scartata |
| Decoder probabilistico con vincoli di simmetria e spread | Decoder originale 0,6902725 | 0,6901094 | −0,0001631 | Conservare l'originale |
| CE inclinata per target, backbone congelato | CE ordinaria riaddestrata 0,68691587 | 0,68684903 | −0,00006683 | Nessun vantaggio specifico della loss |

Il controllo statico forte combina le previsioni di minGRU×8, LRU×3 e TCN×1 mediante regressione pesata per regime, con interazioni tra i due target. È stato stimato su V1: è un controllo di ricerca concreto, non il punteggio della submission in produzione.

Per il gate condizionato, l'IC95% del guadagno V2 è **[−0,00012155; +0,00073225]**. Con gli stessi pesi sul train hold400, il delta è +0,00008684 su tutte le righe dopo warm-up e **−0,00058857** usando `train_pm`. La vera maschera del Train manca: queste ultime verifiche sono diagnostiche, non score ufficiali. Non forniscono la conferma necessaria per promuovere il gate.

## Nuova architettura: implementata e addestrata, con replica più ampia

È stato implementato un backbone causale a due strati basato sulla gated delta rule, mantenendo front-end, testa e ricetta dei controlli. Usa tre teste, chiavi di dimensione 32, valori di dimensione 64, normalizzazione di q/k, decadimento appreso e gate di uscita. È un adattamento piccolo per questo problema LOB, non una riproduzione completa dell'architettura NLP del paper.

Riferimenti primari: [Gated Delta Networks](https://arxiv.org/abs/2412.06464), [implementazione degli autori](https://github.com/NVlabs/GatedDeltaNet), [kernel FLA usato](https://github.com/fla-org/flash-linear-attention/blob/cf9f520fcfef873534132e65e61e12d36b77ab62/fla/ops/gated_delta_rule/chunk.py). Il commit FLA è fissato a `cf9f520fcfef873534132e65e61e12d36b77ab62`; dipendenze aggiuntive isolate sotto `delta/vendor/`.

| Addestramento | Sequenze Train / epoche | Selezione V1 | Punteggio sulla V1 di selezione |
|---|---|---|---:|
| minGRU-H192, seed61103 | 1.024 / 3 | 192 sequenze | 0,67334530 |
| Gated DeltaNet, seed61103 | 1.024 / 3 | Le stesse 192 | 0,67461796 |
| minGRU-H192, seed71103 | 4.096 / 4 | 192 sequenze | 0,70157238 |
| minGRU-H256, seed71103 | 4.096 / 4 | Le stesse 192 | 0,70166209 |
| Gated DeltaNet, seed71103 | 4.096 / 4 | Le stesse 192 | 0,69946018 |
| minGRU-H192 con CE inclinata, seed61103 | 1.024 / 3 | Le stesse 192 del primo pilota | 0,67289605 |

Le due campagne usano sottoinsiemi V1 diversi: non confrontare direttamente i valori assoluti fra seed61103 e seed71103. Questi score scelgono i checkpoint, quindi non sono evidenza fuori selezione.

Il vantaggio DeltaNet iniziale di **+0,00127265** ha motivato la replica da 4.096 sequenze. Nella replica DeltaNet resta sotto entrambi i controlli. H256 ha 523.374 parametri contro 525.050 di DeltaNet: il confronto controlla anche l'aumento di capacità. Tutti e tre condividono gli stessi ID Train, ID V1, batch, quattro epoche, loss e calendario; nessuna distillazione. Le 400 sequenze hold sono escluse dal fit.

Dopo aver congelato i checkpoint, la stessa griglia di blend è stata selezionata su tutta V1 per ogni braccio. DeltaNet ottiene peso 0,025; entrambi i minGRU ottengono peso zero. La successiva V2 completa dà:

- DeltaNet singolo **0,68177528**; minGRU-H192 **0,68212965**; H256 **0,68278941**.
- Blend DeltaNet meno statico **+0,00006432**, IC95% **[−0,00000470; +0,00013332]**.
- r3 dello stesso blend: **0,43413951 → 0,43431369**. Il guadagno è piccolo anche nel regime difficile.
- Conferma hold400 con checkpoint e peso invariati: **−0,00006304** uniforme, **−0,00005118** con `train_pm`; entrambi gli intervalli includono zero.

Il piccolo beneficio di diversità su V2 non si conferma nel controllo aggiuntivo. Questo risultato riguarda la ricetta da 4.096 sequenze/quattro epoche; non esclude ogni possibile DeltaNet ottimizzato su tutto il dataset. Non è stato misurato né rivendicato un runtime CPU da submission per questo nuovo backbone.

## Altre ipotesi realmente messe alla prova

**Ensemble adattivo.** Sono state apprese interazioni direzionali fra famiglie, confrontandole con uno statico già calibrato. Fra le feature causali testate, la selezione favorisce confidenza/disaccordo; età della quotazione e attività non aggiungono beneficio nella selezione. Il guadagno V2 è soprattutto su t1 e r3, ma ritagliare ora una variante su questi risultati sarebbe una nuova scelta sul test: non è stato fatto.

**Struttura congiunta dei target su r3.** Una testa usa i 21 esiti congiunti in tick osservati nel fitting, con decoder Bayes pesato. Due semi, confronto con teste indipendenti riaddestrate, stessi dati e loss correttamente allineata. Peggiora sia il backbone originale sia il controllo equivalente. Il limite è una testa lineare su un backbone congelato: non prova che la dipendenza fra target sia inutilizzabile in ogni rappresentazione.

**Decoder e spread.** Sono stati ottimizzati sei decoder e quattro varianti successive con affine fissata all'identità. I vincoli mantengono positivo il denominatore e regolarizzano le simmetrie delle correzioni. Il non lineare supera il rifit affine, ma perde rispetto al decoder originale. Migliorare le correlazioni dentro ciascun regime non basta: le scale relative possono peggiorare la correlazione globale. Le quattro varianti successive sono state fermate su V1 senza una seconda valutazione V2.

**Obiettivo della loss.** Una diagnosi nuova mostra che adattare le frequenze dei target Train→V1 migliora la NLL ordinaria e peggiora la NLL pesata per ampiezza. Non dimostra una pura label shift né un errore della CE ordinaria. È stata quindi provata una CE con peso `abs(y_k)` separato per target e decoder a media semplice sotto la distribuzione inclinata, evitando la doppia pesatura. L'inizializzazione riproduce esattamente il decoder precedente, incluso epsilon. Sul backbone congelato non supera il rifit ordinario; nel sesto training, end-to-end, perde **0,00044925** rispetto al minGRU equivalente sulla V1 del pilota. Non si giustifica l'estensione di questa ricetta sulla base dei risultati ottenuti.

## Dove concentrare il lavoro successivo

**Non c'è oggi una modifica dimostrata che produca il salto richiesto.** I risultati restringono però le priorità:

1. **Prima di una nuova generazione KD, rendere verificabile la provenienza del teacher per ogni fold.** L'audit precedente ha rilevato artefatti sovrascritti e possibili percorsi di contaminazione: un piccolo incremento locale non è interpretabile senza questa garanzia. Questo è un requisito di misurazione, non un guadagno di score già ottenuto.
2. **Per r3, una nuova prova dovrebbe modificare la rappresentazione causale e includere subito un controllo equivalente.** La sola nuova testa congiunta non risolve il limite osservato. Quali feature o dinamiche funzionino resta da dimostrare; questa campagna non ha confrontato sistematicamente nuovi encoder di eventi o memoria più lunga.
3. **Non investire ora in distillazione o porting AVX2 delle varianti qui provate.** Gate e DeltaNet non hanno confermato il beneficio; gli altri candidati perdono contro i controlli. Un'eventuale nuova architettura dovrebbe superare quel filtro prima del costo di produzione.

L'evidenza consente queste decisioni; non consente di promettere 0,675, un guadagno di leaderboard o l'inutilità generale di una famiglia di modelli.

## Protocollo, verifiche e limiti

Gli array effettivi hanno sequenze da **20.000 righe**, Train 10.607 e Valid 1.873. V1/V2 sono gli split casuali per sequenza di `common.splits()`, rispettivamente 936/937; non un ordinamento temporale. Queste correzioni rispetto al brief sono documentate nell'[audit precedente](/workspace/cx/research_20261103/RAPPORTO.md).

La metrica usata qui concatena le righe valutate: clip di y e predizioni a ±2, peso `abs(y_clipped)`, Pearson globale per target e media dei due target. Non si mediano score per sequenza o regime. Le valutazioni V2 complete coprono **1.759.996 righe** con vera `valid_m`.

Le nuove scelte e i pesi sono congelati prima dei rispettivi test V2. V2 e hold400 sono però stati consultati storicamente dal progetto: non sono test finali mai osservati. Gli intervalli usano bootstrap appaiato di intere sequenze, condizionato ai modelli selezionati; non incorporano tutta la ricerca multipla o la variabilità del training. Gli ausiliari legacy condivisi, compresi Unmix e la maschera stimata Train, restano una limitazione di provenienza dichiarata nei rapporti specifici.

Verificati: parità della metrica con il riferimento; disgiunzione degli ID; hash e congelamento dei checkpoint; decoder e blend equivalenti all'inferenza di riferimento; reset dello stato e causalità dei percorsi nuovi. Per DeltaNet, confronto del kernel con ricorrenza di riferimento e gradienti, più coerenza a blocchi/prefissi entro la tolleranza BF16. Non sono stati modificati `common.py`, i due esperimenti aperti nell'IDE, i teacher di produzione o la submission.

## Artefatti e riproduzione

| Filone | Rapporto e codice |
|---|---|
| Ensemble condizionato | [Rapporto](/workspace/cx/research_round2/ensemble/REPORT.md), [readout causale](/workspace/cx/research_round2/ensemble/causal_readout.py) |
| DeltaNet e controlli | [Risultati e conferma hold400](/workspace/cx/research_round2/delta_eval/REPORT.md), [backbone](/workspace/cx/research_round2/delta/delta_model.py), [trainer](/workspace/cx/research_round2/delta/train_pilot.py) |
| Testa congiunta r3 | [Rapporto](/workspace/cx/research_round2/joint_head/REPORT.md), [risultato autorevole con controllo corretto](/workspace/cx/research_round2/joint_head/matched_full_v2_results.json) |
| Decoder simmetrico e spread | [Rapporto](/workspace/cx/research_round2/decoder/README.md) |
| Trasporto delle frequenze | [Diagnosi](/workspace/cx/research_round2/target_transport/README.md) |
| CE inclinata, testa | [Rapporto](/workspace/cx/research_round2/tilted_head/README.md) |
| CE inclinata, end-to-end | [Rapporto](/workspace/cx/research_round2/tilted_backbone/REPORT.md) |

Comandi della replica dei tre backbone, da `/workspace/cx/research_round2/delta`:

```bash
/venv/main/bin/python train_pilot.py --kind delta --nseq 4096 --epochs 4 --seed 71103 --bs 8 --v1-count 192
/venv/main/bin/python train_pilot.py --kind mingru --nseq 4096 --epochs 4 --seed 71103 --bs 8 --v1-count 192
/venv/main/bin/python train_capacity.py --kind mingru256 --nseq 4096 --epochs 4 --seed 71103 --bs 8 --v1-count 192
```

I comandi riproducono i training e scrivono nelle rispettive cartelle del seed: i risultati esistenti sono già disponibili, quindi non serve rieseguirli per leggere il rapporto. `delta_eval/confirmation4096_s71103/` contiene le copie congelate dei tre checkpoint, il controllo statico, il lock delle scelte, le predizioni e i momenti per il bootstrap.

**Caricamento DeltaNet:** usare `delta_model.build(checkpoint['kind'], checkpoint['dscale'], seed)` e poi `load_state_dict(checkpoint['sd'])`. Il campo legacy `cfg` mantiene il nome minGRU e da solo non ricostruisce la sostituzione del backbone. H256 usa `capacity_model.build`. L'evaluator e i riferimenti di inferenza forniti seguono già questi percorsi.
