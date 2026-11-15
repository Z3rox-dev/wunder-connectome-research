# Microstruttura: fonti primarie e ipotesi verificabile

Ricerca svolta il 3 novembre 2026. Le evidenze sotto motivano un esperimento; non garantiscono un miglioramento sul dataset anonimo della challenge.

| Fonte primaria | Evidenza pertinente | Conseguenza per questo progetto |
|---|---|---|
| Kolm, Turiel, Westray, *Deep order flow imbalance*, Mathematical Finance 2023, [articolo](https://onlinelibrary.wiley.com/doi/full/10.1111/mafi.12413) | Nel loro campione di 115 titoli Nasdaq, input stazionari di flusso d'ordini funzionano meglio degli stati grezzi del book. | Non basta aggiungere un nome architetturale: controllare la rappresentazione. Qui differenze, Unmix e varianti OFI sono già presenti, quindi riproporle identiche non sarebbe una nuova ipotesi. |
| Cont, Cucuringu, Zhang, *Cross-Impact of Order Flow Imbalance in Equity Markets*, Quantitative Finance 2023, [preprint degli autori](https://arxiv.org/abs/2112.13213) | Integrare più livelli migliora la spiegazione dell'impatto; gli OFI ritardati di altri titoli possono contribuire alla previsione, soprattutto a breve orizzonte. | Il secondo blocco di 52 feature merita uno stato causale distinto. Il solo valore contemporaneo e una somma indistinta dei flussi potrebbero perdere la relazione fra eventi dei due strumenti. |
| Lu, Reinert, Cucuringu, *Trade co-occurrence, trade flow decomposition and conditional order imbalance in equity markets*, Quantitative Finance 2024, [paper completo](https://arxiv.org/pdf/2209.10334) | Separano i flussi secondo la vicinanza dei trade nello stesso titolo o in altri titoli. Le categorie mostrano relazioni diverse con rendimenti successivi. Il paper aggrega segnali giornalieri e definisce vicinanze simmetriche nel tempo. | Motivazione della nuova prova: preservare la categoria dell'evento prima di aggregare il flusso. **La definizione originale richiede anche eventi futuri:** non è direttamente usabile nello streaming. Qui la categoria guarda soltanto le otto righe precedenti e non si rivendica una replica del paper. |
| Morariu-Patrichi, Pakkanen, *State-dependent Hawkes processes and their application to limit order book modelling*, [preprint degli autori](https://arxiv.org/abs/1809.08060) | Nelle specificazioni esaminate, eccitazione degli eventi e stato del book interagiscono; spread e sbilanciamento condizionano le dinamiche. | Giustifica confrontare interazioni fra eventi e stato corrente, anziché soltanto contatori indipendenti. Il test qui non stima un processo Hawkes e non ne rivendica i risultati. |

## Cosa era già stato provato

`common.py` contiene differenze, Unmix dei volumi, `hawk`, `qimb`, `qage`, contesti EMA, clock di eventi, path e signature. Esistono inoltre prove esplicite `plots/resid_lgbm.py`, `plots/fresh2_hidflow.py`, `plots/fresh2_tailgbm.py`, `plots/c1_leadlag.py`, `plots/flicker_gbm.py` e `plots/bt_feats.py`. Alcune hanno risultati negativi. `plots/cross_inst2.py` misura correlazioni/co-occorrenze, ma non apprende un residuo usando la decomposizione categoriale causale dei flussi qui implementata.

La novità circoscritta è dunque **marcare il flusso con una categoria di precedenza fra strumenti prima del filtro temporale**. Non si presenta una normale EMA o un normale GBM residuo come nuovo metodo.

## Traduzione causale effettiva

Per ciascuno dei due strumenti, un evento osservabile viene assegnato a quattro classi: nessun evento recente, recente nello stesso strumento, recente nell'altro, recente in entrambi. "Recente" significa nelle righe `t-8 .. t-1`, senza includere future righe. La prima sorgente è il sentinel `x[109] < -5`, la seconda è una variazione del blocco trade `x[96:104]`: sono proxy osservabili, non trade identificati con certezza.

Ogni classe conserva le otto differenze standardizzate delle proprie feature trade. I flussi vengono filtrati con costanti 4, 32 e 256 righe. Per la loro anonimizzazione **non** si afferma che le differenze siano quantità comprate/vendute o misure OFI esatte. Lo stato contemporaneo include otto feature extra e sei riassunti grezzi dei blocchi di volume.

Controlli: hidden192+previsioni; stessi hidden più flussi ordinari; stessi hidden più flussi categorizzati. Tutti provano la stessa famiglia di ridge e lo stesso GBM a 15 foglie; si conserva anche il GBM senza categorie con identici round e alpha del candidato. I risultati numerici, distinti dalle motivazioni bibliografiche, sono nel rapporto dell'esperimento.
