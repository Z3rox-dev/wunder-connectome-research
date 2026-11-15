# DeltaNet: conferma contro ensemble forte e controlli di capacità

È stato completato un confronto reale a tre bracci, seguito dalla scelta del blend su tutta V1 e da **una valutazione V2 con checkpoint e pesi congelati**. Il piccolo vantaggio della prova iniziale non si conferma come miglioramento utile: il blend scelto aggiunge soltanto **+0,0000643 su V2** e perde circa **0,00005–0,00006** nelle due verifiche train-holdout. Nessuna promozione al teacher o alla submission.

## Risultato principale

| Componente / scelta congelata | V2 globale |
|---|---:|
| Ensemble statico forte esistente | 0,69077717 |
| **97,5% statico + 2,5% DeltaNet** | **0,69084150** |
| Miglior aggiunta minGRU-H192 scelta su V1: peso0 | 0,69077717 |
| Miglior aggiunta minGRU-H256 scelta su V1: peso0 | 0,69077717 |
| DeltaNet da solo | 0,68177528 |
| minGRU-H192 da solo | 0,68212965 |
| minGRU-H256 a capacità equivalente, da solo | 0,68278941 |

DeltaBlend−statico: **+0,00006432**, IC95% bootstrap per sequenza **[−0,00000470; +0,00013332]**. Le aggiunte dei due controlli hanno peso0, quindi il confronto del DeltaBlend con ciascuna restituisce lo stesso delta (piccole differenze degli intervalli dipendono dai ricampionamenti Monte Carlo).

Per regime, delta del blend contro statico: r0 **−0,00004716**, r1 **+0,00011777**, r2 **+0,00007788**, r3 **+0,00017418**. In r3 lo statico passa da0,43413951 a0,43431369: lontano da un salto0,41→0,45. Questi dettagli non sono stati usati per modificare il candidato.

## Verifica indipendente dal fit corrente, senza nuove scelte

Lo stesso checkpoint e lo stesso alpha0,025 sono stati applicati alle400 sequenze `common.splits()['hold']`. Intersezione con le4096 sequenze di training DeltaNet: **zero**. Nessun parametro riadattato; SHA256 di checkpoint e selection lock verificati prima/dopo. I momenti del controllo statico coincidono esattamente con quelli della precedente verifica hold400: errore massimo **0**.

| Diagnostica hold400 | Statico | Blend Delta | Delta | IC95% |
|---|---:|---:|---:|---|
| Tutte le righe dopo warm-up | 0,46697147 | 0,46690843 | −0,00006304 | [−0,00017090; +0,00005107] |
| Pesi `train_pm` | 0,62631495 | 0,62626377 | −0,00005118 | [−0,00013993; +0,00003502] |

Manca la vera maschera `is_scored` del train: **queste due righe non sono punteggi ufficiali**. Non confermano il lievissimo guadagno V2; non permettono nemmeno una condanna generale della famiglia DeltaNet.

## Confronto controllato

Tutti e tre i backbone sono stati allenati da zero su **4096 identiche sequenze Train**, seed71103, quattro epoche, stesso ordine di campionamento dichiarato dal trainer, batch8, front-end/head d192, loss e schedule. La verifica qui controlla esplicitamente l'identità dei4096 ID e dei192 ID V1 di selezione checkpoint.

| Braccio | Parametri | Epoca scelta | Punteggio sulle192 V1 del trainer |
|---|---:|---:|---:|
| GatedDeltaNet | 525.050 | 4 | 0,69946018 |
| minGRU-H192 | 449.390 | 4 | 0,70157238 |
| minGRU-H256, stream residuale d192 | 523.374 | 4 | 0,70166209 |

DeltaNet e H256 differiscono in capacità soltanto dello0,32%. Il controllo H256 è stato aggiunto **prima di qualsiasi nuova valutazioneV2**. L'esperimento iniziale1024seq/3ep aveva DeltaNet0,674618 contro minGRU0,673345 su un sottoinsiemeV1 diverso; quei numeri restano evidenza pilota, non il risultato della conferma4096seq.

La baseline forte è il readout statico per regime già allenato su V1 che combina tutte le sei previsioni di minGRU×8, LRU×3 e TCN×1, compreso il cross-mixing dei target. Non è il teacher ETT più debole. Il gate di confidenza sperimentato in precedenza non è incluso.

Su **tutte936 sequenzeV1** è stata selezionata per ciascun braccio la stessa griglia alpha∈{0;0,025;0,05;0,1;0,2;0,3;0,5}, con applicazione globale oppure solo a r3. Alpha condiviso fra i target. DeltaNet sceglie0,025 globale (V1 statico0,69744611→0,69745856, appena+0,00001245); entrambi i minGRU scelgono0. La scelta e tutti gli hash sono scritti prima di V2 in `selection_lock.json`.

## Verifiche e limiti

- Verificati quattro epoch completati e processi training terminati prima di congelare i checkpoint.
- Controllati SHA del costruttore custom e degli asset condivisi indicati dal protocollo del trainer. DeltaNet viene ricostruito con `delta_model.build(kind,dscale,seed)`, non dal `cfg` che resta marcato minGRU; H256 usa `capacity_model.build`.
- Inferenza causale di tutte le20000 righe per sequenza, inclusi99 passi warm-up; stato azzerato fra sequenze. Salvate soltanto predizioni sui passi valutati per V1/V2.
- Metrica locale ufficiale: clip y/p±2, peso abs(y_clipped), Pearson globale sulle righe della maschera vera, media dei due target. Non media di correlazioni per sequenza/regime.
- Bootstrap3000 appaiato per intera sequenza, condizionato a checkpoint e blend già scelti su V1. Non include variabilità del training né correzione per la ricerca storica.
- V1/V2 sono split casuali per sequenza, non temporali. V2 e hold400 sono già stati consultati storicamente nel progetto, pur essendo esclusi dal fit di questo esperimento.
- V1 serve anche a stimare i pesi dello statico e scegliere i nuovi checkpoint: i punteggi V1 non sono evidenza fuori campione.
- Questa è una conferma **a training ridotto4096seq/4ep**, non una prova con tutto il dataset e una ricetta ottimizzata per DeltaNet. Non dimostra che la famiglia sia sempre inferiore; mostra che la configurazione provata non porta il salto richiesto contro l'ensemble già forte.
- Nessuna verifica di distillazione, leaderboard o runtime CPU del backbone DeltaNet. Il riferimento del blend è pronto per ricerca, non un pacchetto di submission.

## Artefatti pronti

Sottocartella `confirmation4096_s71103/`:

- `selection_lock.json`: tutte le scelteV1, griglie, manifest, hash e checkpoint di provenienza.
- `delta_frozen.pt`, `mingru_frozen.pt`, `mingru256_frozen.pt`: pesi reali allenati e congelati.
- `static_control_frozen.json`: copia dei pesi della baseline forte.
- `v1_results.json`, `v2_results.json`, `train_holdout_results.json`: risultati e intervalli completi.
- `*_moments.npz`: momenti globali per sequenza per ricostruire i punteggi/bootstrap.
- `v1_*_predictions.npz`, `v2_*_predictions.npz`: output reali dei tre modelli sui soli passi valutati, con hash del checkpoint.
- `checkpoint_summary.json`, `verification.json`: epoche, capacità, identità degli ID e test del blend.

Nella cartella principale:

- `evaluate_delta_blends.py`: evaluator a due fasi; V2 richiede `--allow-v2` e lock valido, e rifiuta una seconda valutazione se il risultato esiste.
- `confirm_fixed_delta_holdout.py`: conferma hold400 senza fitting.
- `frozen_blend.py`: inferenza standalone NumPy del blend congelato; errore massimo **0** rispetto alla formula batch per tutti i bracci.
- `PROTOCOL.md`, `preflight_cpu.json`: protocollo precedente a V2; allineamento dello statico V1 con il precedente esperimento, errore **0**.

L'evaluator ha usato batch4, limite allocator CUDA2,25GiB; picco PyTorch allocato osservato circa124MB. La conferma hold400 ha richiesto20secondi. Nessun noleggio aggiuntivo o modifica alla produzione.
