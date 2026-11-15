# Flussi condizionati fra strumenti: nuova prova di microstruttura

**Nuova rappresentazione implementata e addestrata, verificata su V2 completa e sul train hold400.** Su V2 il candidato migliora il backbone e l'ensemble statico, ma non supera il controllo GBM che usa gli stessi flussi senza categorie di co-occorrenza. Sul hold400 i piccoli guadagni non si confermano. Non è quindi dimostrato un vantaggio specifico della novità; nessuna promozione. Tutti gli intervalli principali comprendono zero.

## Letteratura e novità

La prova è motivata da tre filoni primari: flussi stazionari del book, impatto ritardato fra strumenti, decomposizione dei trade secondo la vicinanza temporale. La [rassegna con riferimenti e limiti](/workspace/cx/research_round3/microstructure/LETTERATURA.md) distingue ciò che i paper dimostrano dai trasferimenti ipotizzati per la challenge.

In particolare, Lu/Reinert/Cucuringu 2024 classificano trade usando vicinanze anche future e analizzano segnali giornalieri: quella definizione non può essere copiata nello streaming. Qui la classe di un evento dipende soltanto dalle **otto righe precedenti**: recente nello stesso strumento, nell'altro, in entrambi o in nessuno. Le otto differenze standardizzate delle feature trade vengono conservate per classe e filtrate con costanti 4/32/256 righe. La somma delle categorie recupera esattamente il controllo con flussi ordinari.

Gli eventi sono proxy: per i0 `x[109] < -5`; per i1 cambiamento del blocco `x[96:104]`. Le quantità anonime non sono identificate come ordini buy/sell o OFI fisici esatti. Nessuna futura quotazione o etichetta è usata nelle feature. Questa decomposizione non compare nei precedenti esperimenti esaminati; normali differenze, EMA, Unmix, OFI, conteggi Hawkes e semplici GBM residui erano già presenti e non sono rivendicati come novità.

## Protocollo concreto

Backbone congelato `runs/LE8TM_s700_last.pt`, documentato come Train-only, `vrep=0`, `kd=0`, checkpoint finale. Si riusa la cache `research_round2/joint_head`: 512 sequenze Train, 624 V1-fit, 312 V1-select, 160 righe campionate per sequenza con pesi di inclusione. Solo r3 viene modificato: 227 Train +236 V1-fit +115 V1-select, **74.080 righe di fitting e 18.400 di selezione**. Le altre sequenze V1-select entrano comunque nel punteggio globale e restano invariate. Il train hold400 è escluso dal fitting.

Tre insiemi di input:

- `hidden`: due previsioni originali + hidden192;
- `ordinary`: stessi input +14 descrittori contemporanei +48 flussi ordinari;
- `conditional`: stessi input +14 descrittori contemporanei +192 flussi per categoria.

Ogni insieme prova la stessa griglia ridge λ=.01/.1/1/10, oppure un GBM per target a 15 foglie, max_bin63, minimo600 righe per foglia, learning rate .025, L2=20, massimo250 round. Si selezionano round40/100/250 e alpha0/.1/.25/.5/1. Pesi: `abs(clipped y_k)` separato per target, inclusione del campione, V1-fit×3. Nessun epsilon di peso sui target zero.

La selezione ottimizza **la Pearson globale dei due target**, non la media delle correlazioni per sequenza/regime. I modelli rimangono quelli del fitting: nessun refit su V1-select dopo la scelta. `selection_lock.json` congela scelta e hash prima del test esterno. A V2 il regime viene stimato dalle prime99 righe: 347 sequenze sono instradate a r3, mentre la classificazione tramite unità dei target ne assegnerebbe346. Su V1 le due classificazioni coincidono.

| Variante | V1-select globale | Scelta |
|---|---:|---|
| Backbone originale | 0,70192215 | — |
| Hidden, migliore controllo | 0,70214201 | Ridge .01, alpha .25 |
| Flussi ordinari, migliore controllo | 0,70219452 | Ridge .01, alpha .25 |
| Flussi condizionati | **0,70227882** | GBM100, alpha .25 |
| Flussi ordinari, GBM equivalente al candidato | 0,70202142 | GBM100, alpha .25 |

Il vantaggio del candidato sul migliore controllo V1 è **+0,00008430**. Il GBM equivalente è un controllo aggiuntivo congelato: stessa capacità in foglie/round, iperparametri e alpha, cambiano le feature. Il numero dei coefficienti ridge e il numero di feature ricercabili nei GBM non sono identici fra insiemi.

## Conferma V2 completa

Tutte le **937 sequenze /1.759.996 righe valutate**. Sono state reinferite le864.146 righe valutate delle347 sequenze modificate; i momenti del medesimo backbone sulle altre sequenze sono riusati e verificati. Metrica: clip y/p±2, peso abs(y_clipped), maschera vera, Pearson globale per target e media dei target.

| Variante | Backbone + correzione | Ensemble statico forte + stessa correzione |
|---|---:|---:|
| Nessuna correzione | 0,68661226 | 0,69077717 |
| Hidden ridge | 0,68640945 | 0,69043708 |
| Flussi ordinari ridge, migliore controllo V1 | 0,68657326 | 0,69061418 |
| Flussi ordinari GBM100, controllo equivalente | **0,68709928** | **0,69120392** |
| Flussi condizionati GBM100, candidato scelto | 0,68696181 | 0,69104303 |

Il trasferimento all'ensemble usa la **stessa correzione assoluta**, lo stesso alpha e la stessa rappresentazione hidden del backbone: non si riottimizzano coefficienti per il teacher. Lo statico è quello congelato del round2, minGRU×8/LRU×3/TCN×1 con readout per regime e incrocio dei target.

Bootstrap appaiato, 3.000 ricampionamenti di intere sequenze:

| Differenza V2 | Delta | IC95% |
|---|---:|---|
| Candidato meno backbone originale | +0,00034956 | [−0,00033656; +0,00119006] |
| Candidato meno migliore ordinary-ridge V1 | +0,00038855 | [−0,00017990; +0,00099495] |
| Candidato meno GBM equivalente | **−0,00013747** | [−0,00060895; +0,00036105] |
| Statico + candidato meno statico | +0,00026586 | [−0,00042770; +0,00109467] |
| Statico + GBM equivalente meno statico | +0,00042675 | [−0,00007852; +0,00102041] |
| Statico + candidato meno statico + GBM equivalente | **−0,00016089** | [−0,00063755; +0,00034353] |

Il migliore risultato V2 è del controllo GBM, mentre V1 aveva preferito la ridge fra i controlli ordinari. **Non si promuove quel controllo scegliendolo retroattivamente su V2.** Resta un'indicazione da replicare con formula fissa, non una prova della categorizzazione proposta.

## Conferma train hold400, formule e pesi invariati

Sono state applicate tutte e tre le correzioni già congelate alle400 sequenze escluse dal fitting corrente, senza cambiare alpha, route o estimator. Le191 sequenze classificate r3 sono reinferite; gli altri output rimangono identici. SHA del lock invariato e intersezione hold/fitting zero. I momenti dello statico coincidono con la precedente verifica entro2,4e−8 nelle somme non normalizzate.

| Diagnostica | Statico | + ordinary ridge | + GBM equivalente | + candidato condizionato |
|---|---:|---:|---:|---:|
| Tutte le righe dopo warm-up | 0,46697147 | 0,46698830 | 0,46699452 | 0,46684696 |
| Pesi `train_pm` | 0,62631495 | 0,62622104 | 0,62614109 | 0,62604525 |

- Candidato meno statico, uniforme: **−0,00012452**, IC95% [−0,00055334; +0,00024820].
- Candidato meno statico, `train_pm`: **−0,00026969**, IC95% [−0,00065232; +0,00012576].
- GBM equivalente meno statico, uniforme: **+0,00002305**, IC95% [−0,00035387; +0,00036393].
- GBM equivalente meno statico, `train_pm`: **−0,00017386**, IC95% [−0,00059201; +0,00023504].

Manca la vera maschera di scoring del Train: **queste sono diagnostiche, non score ufficiali**. Non confermano né il candidato né il piccolo incremento del controllo GBM. Il candidato resta sotto quel controllo anche qui, ma gli intervalli dei confronti includono zero. Una futura prova sul flusso ordinario richiede un protocollo nuovo: questi risultati non giustificano selezione retroattiva, distillazione o porting.

## Diagnosi dei sottogruppi, senza nuove scelte

Nel r3 il candidato trasferito allo statico passa da0,43413951 a0,43498866. La diagnosi mediante cluster legacy mostra che il vantaggio si concentra in c1: **0,37894049→0,38375736** su63 sequenze. c0 passa0,45756319→0,45657805, c2 0,45110522→0,45091534. Il singolo elemento fuori dai tre cluster appartiene al caso di classificazione di regime discordante.

Questi cluster non sono input del modello e non decidono dove applicarlo. Non si costruisce a posteriori una variante "solo c1". Le importanze di split del GBM attribuiscono circa metà del gain di fitting ai flussi categorizzati, prevalentemente alla costante256; sono misure descrittive in-sample, non contributi causali né una ragione per scegliere nuovi iperparametri su V2.

## Verifiche e artefatti

`verification.json`: tre prefissi reali da2.200 righe, batch/stream errore massimo3,6e−15; perturbare tutte le righe dopo1000 lascia identico il prefisso; reset esatto; somma categorie uguale ai flussi ordinari entro1,2e−7; metrica concorde con riferimento entro4,6e−17. `stream_verification.json` verifica anche il readout allenato su righe reali: massimo errore5,6e−8, identità fuori r3 e reset esatti.

Il confronto V2 ricostruisce i momenti originali entro6,7e−10 nelle somme non normalizzate. Cache circa50MB, training/selezione75,4s CPU a due thread; V2 circa78,1s; hold400 circa65,9s; picco PyTorch143,7MB. Nessun noleggio aggiuntivo e nessun file preesistente modificato.

File principali: `marked_flow.py`, `run.py`, `protocol.json`, `selection_lock.json`, `v1_results.json`, `v1_strong_transfer.json`, `evaluate_v2.py`, `v2_results.json`, `v2_moments.npz`, `matched_control_diagnostics.json`, `stream_readout.py`, `verification.json`, `stream_verification.json`. I sei GBM e le ridge sono pesi realmente allenati, conservati nella stessa cartella. `confirm_hold400.py` applica le tre correzioni congelate senza alcun fitting; risultati e momenti sono in `hold400_results.json` e `hold400_moments.npz`.

Limiti: V2 e hold400 sono stati consultati storicamente dal progetto. Gli intervalli sono condizionati alla selezione V1 e non correggono tutta l'esplorazione o la variabilità del training. Il fitting usa160 campioni per sequenza; la conferma V2 usa tutte le righe valutate. Restano gli ausiliari legacy Unmix/maschera. Nessun risultato misura leaderboard, runtime CPU completo o vantaggio end-to-end di un nuovo backbone.
