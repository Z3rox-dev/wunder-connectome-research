Pilota LoRA: risultati V1 sui backbone700 e800, 3 novembre2026.

Il rango32 condiviso supera appena la soglia preregistrata rispetto alla sola testa sul backbone700, ma il guadagno non si replica sul backbone800. L2-SP già disponibile è migliore su entrambi. Quattro adattatori per regime non migliorano il controllo700. Il filone si chiude senza promozione e senza leggere nuova V2.

| Metodo, epoca3 | Score V1tune312 |
|---|---:|
| Head-only storico | 0.698902153 |
| Head-only matched99 | 0.698902455 |
| Fine-tuning completo | 0.698733257 |
| LoRA condiviso rango32 | 0.699107361 |
| LoRA quattro regimi rango8 | 0.698849679 |
| L2-SP .01 già disponibile | 0.699538298 |

Il guadagno shared−head99 è+0.000204906, CI95 appaiato per sequenza[−0.001046124,+0.001420464]. Supera la soglia+0.0002 per soli0.000004906. Shared−L2-SP è−0.000430937, CI95[−0.001309876,+0.000489429]. Il criterio originale resta documentato come superato; il confronto L2-SP, aggiunto come verifica pratica dopo il primo risultato, impedisce di presentarlo come migliore ricetta disponibile.

Regime−head99 è−0.000052777; regime−shared è−0.000257682, CI95[−0.000921615,+0.000401683]. Non emerge un beneficio dalla specializzazione con questa ricetta. Anche un esito positivo non avrebbe isolato il solo routing, perché il rango attivo per sequenza differisce32 contro8.

I bootstrap usano4.000 ricampionamenti appaiati delle312 sequenze e sono descrittivi sullo split di selezione. Non includono variabilità di training o ricerca storica. `results_v1.json` contiene score per target/regime causale, confronti e hash dei momenti.

La verifica finale di tutti i checkpoint è passata: tensori finiti, corpo e decoder identici bit per bit alla sorgente, trainabili esattamente5.790 nel controllo e42.654 nei due bracci LoRA. I pesi LoRA hanno modifiche non nulle in entrambi i layer e in tutti i regimi. `final_audit.json` riporta le norme. Il massimo allocato da PyTorch è303.118.336byte; i tre run hanno richiesto rispettivamente239.6,274.1 e125.7secondi con diversa contesa della GPU. Nessun noleggio aggiuntivo.

La replica del solo condiviso e del controllo head99 è conclusa con seed91103, stessi624fit/312tune, tre epoche e tutti gli iperparametri invariati. `replica800/lock.json` è stato scritto prima del primo batch. La replica usa un altro backbone sulla stessa V1, quindi non è una conferma su nuovi dati. Non sono stati fatti ritocchi dopo l'esito.

| Metodo sul backbone800, epoca3 | Score V1tune312 |
|---|---:|
| Head-only storico | 0.696918220 |
| Head-only matched99 | 0.696917511 |
| LoRA condiviso rango32 | 0.696838052 |
| L2-SP .01 già disponibile | 0.697462051 |

Shared800−head99 è−0.000079459, CI95[−0.001439832,+0.001227478]. Shared800−L2-SP è−0.000623999, CI95[−0.001560462,+0.000384954]. `replica800/results_v1.json` conserva score e hash dei momenti per sequenza salvati nei file `epoch3_v1_moments.npy`; `replica800/final_audit.json` verifica checkpoint, decoder, corpo congelato e finitezza. I cinque run completi hanno richiesto766.8secondi di tempo dei processi, con contesa variabile; tutta la cartella occupa29MiB. Non si misura qui una media di predizioni fra i due backbone: i numeri sono score separati.

Conclusione limitata alla ricetta testata: l'adattamento a basso rango non aggiunge un miglioramento stabile e non batte il controllo pratico L2-SP. Il risultato non esclude ogni possibile inizializzazione, rango o learning rate LoRA; non viene però usato per aprire un'altra griglia o selezionare su V2.

Motivazione e limiti dei paper sono in `README.md`: [LoRA](https://arxiv.org/abs/2106.09685), [MTLoRA](https://arxiv.org/abs/2403.20320), [ST-LoRA](https://arxiv.org/abs/2404.07919). L'esperimento modifica le proiezioni input→gate/candidato minGRU, non una matrice hidden-to-hidden assente nella cella.
