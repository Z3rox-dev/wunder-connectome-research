# Campagna di ricerca — 3 novembre 2026

La campagna comprende **35 training di fine-tuning, controlli e repliche, sei teste temporali e15 fonti scientifiche verificate**, oltre alle prove di microstruttura e CPU. Ha prodotto una correzione numerica isolata, ma **non ha ancora dimostrato un incremento robusto da trasferire alla leaderboard**. Il guadagno delle nuove loss sulle reti singole non si traduce automaticamente in un teacher migliore. I dettagli, i protocolli scritti prima dei test e i checkpoint sono conservati in questa cartella.

## Risultati predittivi confermati

Questi sono confronti fra gli stessi parent Train-only700/800, rifittati sulle936 sequenze V1 e valutati sulle937 V2. Lo statico è il controllo fissato nel round2, **non una dichiarazione che sia il miglior ensemble storico del progetto**. Non confrontare questi score con quelli in-sample dei modelli addestrati anche su V2 o con il punteggio del sito.

| Metodo | Score V2 della coppia | Score V2 del blend con statico |
|---|---:|---:|
| Statico del confronto | — | 0,69077717 |
| Fine-tuning della sola testa | 0,68948524 | 0,69098206 |
| Fine-tuning ordinario completo | 0,68938111 | **0,69138734** |
| Loss con momenti globali, ispirata a B2P | 0,68961824 | 0,69128717 |
| B2P + ancoraggio L2-SP | **0,69002946** | 0,69118540 |

In tutte le coppie si mediano le previsioni dei modelli prima di calcolare la metrica, non i loro score.

Il combinato supera head-only di **+0,00054422** come coppia di reti, con IC95% **[−0,00013843; +0,00119723]**. Il blend B2P perde **−0,00010017** contro il blend con fine-tuning ordinario, IC95% **[−0,00037038; +0,00017406]**. Entrambi gli intervalli comprendono zero. I due confronti erano dichiarati prima di questa valutazione; anche gli IC97,5% per i due endpoint comprendono zero.

La differenza di complementarità conta: le previsioni B2P sono più correlate allo statico rispetto a quelle del fine-tuning ordinario, con scale simili. La piccola superiorità della coppia B2P è concentrata in r3; togliendo r3, il delta V2 B2P−FT scende a circa+0,000003. È una diagnosi successiva al test, non una nuova regola di routing.

Sulle400 sequenze escluse dal Train originale, il quadro cambia. Il blend combinato perde contro il blend head-only di **−0,001255** usando `train_pm`, IC95% **[−0,002068; −0,000531]**. Il blend B2P supera quello con fine-tuning ordinario di **+0,000548**, IC95% **[+0,000181; +0,000914]**, ma rimane sotto lo statico. Questi confronti sono blend−blend, mentre il primo endpoint V2 sopra è coppia−coppia. Il controllo riguarda il vecchio periodo e usa pesi stimati: rivela sensibilità al dominio, senza dimostrare quale metodo vincerà nel futuro. Non è stato usato per ritoccare i coefficienti.

Riferimenti locali: [conferma V2](confirmation/RESULTS.md), [controllo hold400 e diagnosi](confirmation_hold400/REPORT.md), [loss globale](global_correlation/REPORT.md), [L2-SP e controlli](finetune/REPORT.md).

## Due nuove rappresentazioni che non superano i controlli

**Memoria degli eventi.** Attenzione agli ultimi otto stati salvati ai cambi quota, contro identica attenzione a ritardi fissi e una MLP sullo stato corrente. Sei teste, due semi per variante. La selezione V1 favoriva gli eventi, ma su V2 perdono **−0,000730** rispetto ai ritardi fissi; IC95% [−0,001559; +0,000045]. Non promossa. [Protocollo e risultati](temporal/REPORT.md).

**Co-occorrenza dei flussi fra strumenti.** Feature costruite esclusivamente dal passato, confrontate con flussi ordinari a parità di modello. Il blend condizionato raggiunge0,691043 su V2, ma il controllo con flussi ordinari arriva a0,691204. Nessun vantaggio specifico della nuova rappresentazione; sul hold400 non c'è conferma. [Protocollo e risultati](microstructure/REPORT.md).

## Trasferimento agli student e adattamento ricorrente

**Student STETT96/197.** La coppia originale ottiene0,68973689 su V2; il fine-tuning ordinario0,69068603; il combinato0,69096128. L'incremento combinato−ordinario è **+0,00027524**, IC95% **[−0,00080063; +0,00135584]**. Rispetto agli originali il delta è+0,00122439, ma gran parte viene già dal fine-tuning ordinario. Entrambi i singoli mostrano un delta positivo rispetto al controllo; la media dei due attenua il vantaggio. Il combinato preserva meglio r3, perdendo parte del guadagno sugli altri regimi. Sono quattro nuovi training a ricetta fissa, senza nuova scelta su V2. **Il confronto è labels-only: non dimostra superiorità sul F-step di produzione con KD30.** [Rapporto e verifiche](finetune/student_transfer/REPORT.md).

**Adapter ricorrenti LoRA.** Sul parent700, il rango32 condiviso supera head-only di+0,00020491 su V1-tune ma perde−0,00043094 rispetto a L2-SP. I quattro adapter rango8 per regime sono peggiori del condiviso di−0,00025768. La replica sul parent800 dà shared−head **−0,00007946** e shared−L2 **−0,00062400**: il piccolo guadagno non si replica. Nessuna nuova V2. Sono stati aggiunti controlli head-only con identica segmentazione del warm-up, evitando di attribuire all'adapter differenze numeriche dovute al chunking. [Protocollo e risultati](adapters/RESULTS.md).

**Conservazione della distribuzione del parent.** La migliore KL sui logits ottiene0,69962758 su V1-tune, contro0,69902947 per la MSE sulle due uscite e0,69953830 per L2-SP. Il margine sul miglior controllo è solo **+0,00008928**, sotto la soglia0,0002 prestabilita; nessun nuovo test V2. Il confronto KL/MSE cambia anche ponderazione e normalizzazione: non identifica il solo tipo di vincolo. [Tre training, protocollo e review indipendente](function_anchor/REPORT.md).

## Prova supervisionata sulla rappresentazione Unmix

L'audit del codice trova `W`, `sl` e `cum` di Unmix registrati come buffer: il normale full fine-tuning li lascia congelati. Le precedenti prove `pnlflow2` e `queue_tunmix` stimano le trasformazioni senza il target; rimozione di Unmix e feature già trasformate non equivalgono a supervisionare il demixing.

Due nuovi training hanno mantenuto il medesimo L2-SP, rendendo addestrabili le matrici Unmix (484 parametri nuovi) oppure anche320 perturbazioni delle pendenze delle spline. Le pendenze restano positive, con i piccoli residui numerici ai nodi già presenti nell'implementazione originale. Prima del training sono state verificate parità iniziale di forward/stato/export, gradienti e ricaricamento nei buffer standard.

Il controllo L2-SP ottiene0,69953830 su V1-tune; **W addestrabile0,69954233**, delta+0,00000403; **W+spline0,69956586**, delta+0,00002756. I parametri sono cambiati realmente, ma nessuno dei due incrementi raggiunge la soglia preregistrata+0,0002. Nessuna replica800 o nuova V2 per queste ricette. Il risultato riguarda questo adattamento di tre epoche; non prova che qualsiasi apprendimento supervisionato della rappresentazione sia inutile.

L'export del singolo modello conserva nomi e forme. In un ensemble con demixer diversi, riutilizzare il front-end del primo membro sarebbe però scorretto: una futura integrazione dovrà gestire separatamente le trasformazioni e misurare il costo. [Risultati e verifiche](finetune/unmix_screen/REPORT.md), [disegno](finetune/unmix_screen/DESIGN.md).

## Coerenza numerica dell'inferenza

La diagnosi ha localizzato una discontinuità nel front-end Unmix: piccoli errori di arrotondamento possono cambiare il massimo usato dal one-hot, con differenze fino a1 nelle feature. Una prova isolata calcola interpolazione e accumuli in float64 e usa `W(g(x)−g(prev))` prima dell'arrotondamento. Gli estremi delle spline sono canonizzati a float32 per coincidere con l'header C. Il resto della rete e i pesi rimangono invariati.

Nei primi4000 passi il massimo errore C/PyTorch streaming passa da **0,03017 a0,000571** sul modello sorgente e da **0,02317 a0,001431** sul candidato. Altre32000 righe reali e50000 casi sintetici mirati non mostrano alcun disaccordo nel one-hot. Sullo student STETT96, quattro sequenze complete,80000 righe, il massimo errore C/PyTorch streaming è **0,000735**, con reset esatto.

La verifica complessiva dello student resta formalmente **fallita**: PyTorch con tutta la sequenza da20000 righe in un solo blocco differisce dallo streaming fino a0,001473, oltre la soglia prefissata0,001; con blocchi127 l'errore è circa5e−6. Non sono state allargate le tolleranze. Con blocchi1000, usati nei valutatori di ricerca, il massimo errore C/PyTorch scende da **0,019417 a0,000739** e le righe oltre0,01 da12 a0 sulle stesse80000 righe. Il test C è promettente ma non certifica il pacchetto completo o i60 minuti del server. Il costo locale aggiuntivo misurato è piccolo e variabile, non nullo per definizione. Non sono stati letti target per queste prove, quindi **non si rivendica un miglioramento di score**.

Artefatti: [rapporto completo](unmix_numerics/REPORT.md), [implementazione isolata](unmix_numerics/probe.py), [replica sullo student](unmix_numerics/student_results.json), [fuzz indipendente](unmix_numerics/fuzz_results.json). La prima versione è archiviata in `unmix_numerics/v1/`; nessun kernel di produzione è stato sostituito.

## Letteratura e priorità motivate dai dati

Le [fonti scientifiche e il collegamento ai test](LETTERATURA.md) includono B2P-Corr, L2-SP, Event History Over Scale, studi OFI e co-occorrenza, LoRA/MTLoRA/ST-LoRA e Learning without Forgetting. Il codice esistente e `PLAN.md` sono stati consultati per distinguere nuove prove da piste già chiuse.

I risultati orientano la ricerca verso **adattamento limitato e conservazione dell'informazione del parent**, anziché assumere che una nuova loss o una rete migliore da sola migliori l'ensemble. Per un teacher, il controllo decisivo è il contributo aggiuntivo rispetto a una sostituzione di pari costo/capacità; per uno student, è il confronto con una ricetta equivalente già forte. Gli eventuali vincitori devono poi superare repliche e la verifica del percorso CPU.

Non deduciamo il margine recuperabile dagli oracle con informazioni future e non assumiamo che i target siano rendimenti osservabili a10/100 passi. Le correzioni al brief iniziale sono in [audit del primo round](/workspace/cx/research_20261103/RAPPORTO.md).

La [nota sul test F-step aperto nell'IDE](NOTA_FSTEP.md) documenta inoltre una differenza concreta: nell'attuale `train.py`, `--validonly v1` usa pesi di riga uniformi, mentre `--validonly true` seleziona V1 con la vera maschera. I nostri confronti mantengono esplicitamente la stessa maschera in tutti i bracci. La variante con maschera è già stata esplorata storicamente: questa osservazione serve a interpretare il test attuale, non è presentata come una nuova tecnica vincente. Il file in esecuzione dell'utente è stato lasciato invariato.

## Riproducibilità e limiti

- Metrica: clip y/p±2, peso assoluto del target clippato, vera maschera Valid, Pearson globale per target e media dei due. Gli split V1/V2 sono casuali per sequenza, non cronologici.
- La scelta iniziale usa624V1 per fit delle nuove reti e312V1 per selezione. Il readout dello statico era però già stato fit su tutta V1: le312 sequenze non sono escluse dal fitting di quella componente, limite comune ai blend confrontati e dichiarato prima di V2. I refit finali su936V1 usano epoca3 e iperparametri già congelati; la conferma V2 comprende1.759.996 righe valutate.
- Gli intervalli ricampionano intere sequenze in modo accoppiato:3000 volte per i confronti V2/hold principali e student;4000 per LoRA su V1. Sono condizionati a training e scelte fissate; non includono tutta la ricerca storica né la variabilità fra nuovi training. V2 è stato riutilizzato nel progetto, quindi non è un test finale intatto.
- I gradienti delle reti principali Train-only700/800 escludono hold400; statistiche e ausiliari legacy conservano i limiti di provenienza dichiarati, quindi quel controllo non è un test finale integralmente indipendente. Gli student STETT hanno visto tutto Train e sono esclusi da quel controllo. Le limitazioni delle genealogie teacher sono dichiarate nei rispettivi manifest.
- Una modifica concorrente di `common.py` ha fatto arrestare le guardie prima di nuovi run. È stata recuperata una copia esatta con SHA256 `59665459…1901f1`, verificata e importata privatamente. Il file corrente dell'utente e i protocolli originali sono stati preservati.
- Nessun nuovo noleggio Vast e nessuna submission inviata. Tutto il calcolo usa l'istanza esistente. L'autorizzazione a eventuali noleggi resta limitata a0,50€/ora.

L'indice delle35 prove completate, con checkpoint e hash, è [EXPERIMENT_INDEX.json](EXPERIMENT_INDEX.json). Tutti i training e le verifiche di questa campagna sono terminati; non rimangono job di ricerca in esecuzione da questo gruppo. Nessuna nuova ricetta predittiva è stata promossa alla submission.
