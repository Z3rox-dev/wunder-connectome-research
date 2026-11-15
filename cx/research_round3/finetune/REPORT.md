# Nuovo F-step con ancoraggio ai pesi preaddestrati

**Selezione V1, replica e trasferimento agli studenti completati; la conferma V2 della combinazione B2P+L2-SP mostra piccoli vantaggi incerti, senza un vantaggio specifico sul teacher.** L'ancoraggio L2-SP migliora i due controlli sia sul backbone700 sia sull'800 in V1. La conferma V2 riguarda però la combinazione selezionata, non isola L2-SP. Il trasferimento labels-only agli studenti STETT misura **+0,00027524 rispetto al fine-tuning equivalente**, IC95% **[−0,00080063; +0,00135584]**.

La [conferma comune](/workspace/cx/research_round3/confirmation/RESULTS.md) misura sulla V2 completa **0,69002946** per la coppia combinata contro **0,68948524** head-only: **+0,00054422**, IC95% **[−0,00013843; +0,00119723]**. Il secondo endpoint, B2P nel teacher contro il fine-tuning ordinario equivalente, è **−0,00010017**. Gli intervalli includono zero; non si rivendica un guadagno di leaderboard. Nessun alpha o iperparametro è stato modificato dopo la conferma.

## Risultato del confronto controllato

Training su624 sequenze V1-fit; valutazione su312 V1-tune. Tutti i valori della tabella sono **singoli modelli**, non punteggi di un ensemble delle previsioni.

| Sorgente Train-only | Full fine-tuning | Solo testa, corpo congelato | L2-SP λ0,01 | Δ L2-SP vs full | Δ L2-SP vs testa |
|---|---:|---:|---:|---:|---:|
| LE8TM_s700_last | 0,69873326 | 0,69890215 | **0,69953830** | +0,00080504 | +0,00063615 |
| LE8TM_s800_last | 0,69646217 | 0,69691822 | **0,69746205** | +0,00099988 | +0,00054383 |

Per700 sono stati selezionati λ/epoca; per800 sono rimasti fissi **λ0,01 ed epoca3**, usando un diverso checkpoint Train e un diverso ordine dei batch. La seconda prova replica il segno con un altro backbone, ma usa le stesse312 sequenze V1-tune: non costituisce un nuovo dataset indipendente.

Il guadagno di L2-SP su full fine-tuning è soprattutto in r3: **+0,00333/+0,00470** nei due parenti; r2 migliora, r0/r1 peggiorano lievemente. Non è stata introdotta una selezione per regime a posteriori. Gli intervalli per sequenza sui312 esempi includono zero e non correggono la selezione o la ricerca storica.

Il controllo solo testa è stato aggiunto prima di V2, per verificare che il guadagno non derivasse semplicemente dal congelamento delle feature. Il corpo dei due checkpoint head-only è **bitwise identico** alla sorgente; i pesi della testa risultano effettivamente aggiornati.

## Ipotesi dalla letteratura e novità locale

La penalità è ispirata a [Li, Grandvalet e Davoine, ICML2018](https://proceedings.mlr.press/v80/li18a.html): nel trasferimento, avvicinare i pesi al modello preaddestrato può conservare rappresentazioni utili. Qui l'applicazione al passaggio Train→V1 è un'ipotesi verificata sperimentalmente; non si trasferiscono automaticamente al LOB le evidenze del paper in visione.

`loss = loss_standard + (lambda/2) * sum_body ||theta - theta_source||²`

La testa `head.weight/head.bias` non riceve questa penalità. Il decadimento AdamW0,01 resta identico in tutti i bracci: è una **variante con ancoraggio aggiuntivo ispirata a L2-SP**, non una riproduzione esatta della regolarizzazione del paper. A inizializzazione il termine e il suo gradiente sono zero.

Non è una nuova media dei pesi o una ripetizione delle vecchie prove WiSE-FT/SWA/soups. Il registro locale aveva già chiuso WiSE-FT e surgical fine-tuning sui precedenti studenti; non conteneva questa penalità verso il checkpoint sorgente. Il nuovo controllo head-only è invece eseguito sullo stesso identico backbone/dataset della presente prova. Altre fonti e differenze sono in [LITERATURE.md](/workspace/cx/research_round3/finetune/LITERATURE.md).

## Protocollo eseguito

- Sorgente700: `runs/LE8TM_s700_last.pt`, con hash iniziale fissato; sorgente800: analogo checkpoint e log originali. Entrambi `kd=0`, `vrep=0`, nessuna inizializzazione da un altro modello; `_last` fisso. Il flag storico nominale `addvalid=v1` non aggiunge righe quando `vrep=0`.
- Split: `RandomState(91339).permutation(common.splits()['v1'])`, primi624 fit e altri312 tune. V2 non entra in training o selezione. Decoder `m1/m0`, dscale e trasformazioni legacy restano quelli sorgente.
- Sequenze complete da20.000 righe; TBPTT1000, batch8, tre epoche, AdamW2e-4/wd0,01, OneCycle con `pct_start=.05`, `final_div_factor=50`, clipping del gradiente a1.
- Loss: Pearson pesata per chunk +0,1 MSE pesato +somma delle due cross-entropy. Pesi di riga `.1+valid_m`, prime99 righe a peso zero; target clip±2. Pearson clippa anche le predizioni, MSE usa le predizioni non clippate, come la ricetta di controllo.
- Grid predefinita sul700: λ0/0,01/0,1/1 ed epoche0/1/2/3. Risultati migliori rispettivi **0,69873326 / 0,69953830 / 0,69951873 / 0,69911074**, tutti a epoca3. Scelta congelata in `grid_selection_lock.json` prima della replica800 e prima di V2.
- Seed di fine-tuning81103 sul700 e91103 sull'800. Medesimo ordine dei batch fra varianti di ogni sorgente. Nessun teacher KD nel nuovo fine-tuning.

La distanza quadratica del corpo dalla sorgente700 a fine training passa da30,845 nel full fine-tuning a1,591 con λ0,01, 0,0962 con λ0,1 e0,00285 con λ1. È una verifica del comportamento della penalità, non la prova che tale distanza spieghi causalmente il punteggio.

## Controlli, risorse e portata

`verification.json` controlla identità del checkpoint sorgente, separazione fit/tune/V2, metrica ufficiale (errore massimo **2,08e-17**), gradiente iniziale dell'anchor nullo e gradiente isolato corretto, parametri finiti, tabelle decoder immutate. `head_control_results.json` verifica anche il corpo completamente congelato dei controlli head-only.

Le sorgenti condividono gli ausiliari legacy Unmix e modello della maschera Train; quest'ultimo ha usato V1. V2 è stato consultato in ricerche storiche. Questi limiti di provenienza restano dichiarati, anche se la nuova griglia non legge V2. Il campo ridondante `source_log` nei manifest della replica800 eredita il percorso700: `source_provenance.log` e gli hash indicano correttamente800; [metadata_note.json](/workspace/cx/research_round3/finetune/metadata_note.json) documenta l'errore descrittivo senza modificare gli artefatti originali.

I nuovi checkpoint hanno la stessa architettura delle sorgenti: **nessuna operazione aggiunta all'inferenza**. Non è ancora stato esportato o validato un pacchetto CPU di submission. Otto training da tre epoche hanno completato la selezione/replica (quattro grid, due800, due head-only). Picco PyTorch circa329MB per full/L2 e305MB per head-only; esecuzione sulla GPU esistente, zero noleggi nuovi. Le durate per job includono contesa con altri esperimenti e non equivalgono a ore GPU dedicate.

## Conferme e trasferimento completati

Sono stati completati i refit **head-only e full fine-tuning su tutta V1**,700/800, tre epoche e semi invariati; hash, tabelle decoder e separazione da V2 verificati in `refit_head_manifest.json` e `refit_full_manifest.json`. Sono quattro training aggiuntivi ai primi otto. Il confronto fra ensemble su V1 ha scelto head-only come controllo della coppia autonoma e fullFT come controllo più forte del contributo al teacher. Nessuno score in-sample del refit è stato usato per scegliere un nuovo checkpoint. Il confronto finale V2 è quello riportato sopra e nel rapporto comune; non sostiene ancora una promozione.

La preparazione per trasferire la ricetta agli studenti STETT96/197 è in `student_provenance.json`: sono compatibili dimensionalmente e la ricetta documenta Train-only con teacher ETT. Tuttavia i membri del teacher erano selezionati su V1, alcuni log storici mancano, e gli studenti hanno visto **tutte le400 sequenze hold** del Train. Quello split non può essere usato come loro holdout. `student_transfer.py` e `student_transfer_protocol.json` hanno fissato prima della conferma dei parenti il confronto labels-only fullFT contro combined, iperparametri e tre epoche; non è un confronto contro il F-step KD30 di produzione. Il trasferimento è stato avviato dopo il risultato positivo ma incerto dei parenti, senza cambiare alcun iperparametro. Tutti e quattro i fine-tuning sono completati, a epoca3 fissa, e i checkpoint sono congelati in `student_transfer/evaluation_lock.json`. È un endpoint aggiuntivo condizionato alla decisione di proseguire.

Durante questa fase il file condiviso `common.py` è stato modificato esternamente. La guardia degli hash ha fermato i due combined prima del training. È stata recuperata una copia **identica byte per byte** al sorgente preregistrato, SHA `59665459…`, senza alterare il file condiviso. I controlli fullFT avevano già importato quella versione prima della modifica. `student_transfer_frozen.py` e `student_evaluate_frozen.py` eseguono la stessa ricerca con import e guardie indirizzati alla copia congelata; protocolli scientifici, originali e log dei fallimenti restano immutati. Il manifest di migrazione e i diff documentano le sole modifiche operative.

La [valutazione studenti completa](/workspace/cx/research_round3/finetune/student_transfer/REPORT.md) misura sulla V2 **0,68973689** per la coppia originale, **0,69068603** per fullFT e **0,69096128** per la combinazione. Rispetto all'originale il guadagno combinato è **+0,00122439**, IC95% **[−0,00004277; +0,00247515]**; rispetto al controllo equivalente l'intervallo è quello in apertura. Tutti includono zero. La combinazione limita la perdita del fullFT in r3, ma resta leggermente sotto l'originale in quel regime. Non sono cambiati pesi di ensemble o iperparametri dopo V2 e non si confronta il risultato con il F-step KD30 di produzione.

La verifica CPU dei momenti studenti riproduce tutti gli score con errore massimo2,22e-16 e conferma hash, maschere e split disgiunti. Sono completati **diciotto fine-tuning** in questo filone: otto per griglia/repliche/controlli testa, quattro refit dei controlli, quattro trasferimenti studenti e due screen del demixing supervisionato. I checkpoint rimangono artefatti di ricerca, senza promozione automatica alla submission.

## Nuova prova sulla rappresentazione: Unmix trainabile

Il [successivo screen supervisionato del demixing](/workspace/cx/research_round3/finetune/unmix_screen/REPORT.md) ha verificato una componente prima congelata anche nel full fine-tuning: le matrici W e le spline erano buffer. Sono stati provati W trainabile (484 parametri) e W con spline a pendenze positive (804 parametri complessivi), sul700 con gli stessi624/312 ID e controllo L2-SP. I risultati a epoca3 sono **0,6995423325** e **0,6995658588**, incrementi appena **0,00000403** e **0,00002756**. Nessuno supera la soglia preregistrata controllo+0,0002: non si avvia replica800 né si legge V2. Preflight, review indipendente e verifica dei checkpoint confermano che i nuovi parametri si aggiornano realmente e che gli altri buffer rimangono fissi.

## File riproducibili

- `experiment.py`, `protocol.json`, `split_ids.npz`: prima griglia immutabile.
- `lambda_*_s81103/`: checkpoint reali di ogni epoca, momenti V1, manifest e selezione.
- `replica.py`, `replica_LE8TM_s800/`: replica su seconda sorgente, epoca3 fissa.
- `head_only.py`, `headonly_LE8TM_s700/`, `headonly_LE8TM_s800/`: controlli equivalenti con corpo congelato.
- `refit.py`: refit full-body/anchor su tutta V1, senza nuova selezione.
- `replication_results.json`, `head_control_results.json`, `grid_selection_lock.json`: confronti e identità dei pesi.
- `verify.py`, `verification.json`: controlli della prima griglia; verifica head-only nel relativo JSON.
- `LITERATURE.md`, `student_provenance.json`: fonti e preparazione del trasferimento.
- `student_transfer/REPORT.md`, `v2_results.json`, `v2_moments.npz`, `verification.json`: endpoint studenti concluso e controllato.
- `student_runtime_migration.json`, `recovered_common.py`: provenienza dell'esecuzione congelata dopo la modifica esterna del sorgente condiviso.
- `unmix_screen/REPORT.md`, `unmix_adapt.py`, `unmix_screen.py`, `unmix_verify.py`: prova nuova sulla rappresentazione, conclusa sotto soglia senza accesso V2.
