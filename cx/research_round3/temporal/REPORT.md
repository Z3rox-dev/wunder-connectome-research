# Memoria esplicita degli eventi: esperimento nuovo e verifica V2

**Esito: il vantaggio nella selezione V1 non si conferma.** Sono state realmente addestrate sei teste residuali: tre rappresentazioni × due semi. L'attenzione sugli ultimi otto eventi perde contro la stessa architettura applicata a lag di righe nella verifica completa V2. Non è stata promossa alcuna variante.

| Variante congelata su V1 | V1-select, 312 sequenze campionate | V2, tutte le 937 sequenze |
|---|---:|---:|
| Backbone originale | 0,70192215 | 0,68661226 |
| MLP sugli stati correnti | 0,70260638 | 0,68690257 |
| Attenzione su otto lag di righe | 0,70232129 | 0,68710557 |
| Attenzione sugli ultimi otto eventi | **0,70323803** | **0,68637556** |

Eventi meno lag: **−0,00073001**, IC95% bootstrap appaiato di sequenze **[−0,00155934; +0,00004526]**. Eventi meno backbone: **−0,00023670**, IC95% **[−0,00111542; +0,00061242]**. Eventi meno MLP corrente: **−0,00052701**, IC95% **[−0,00137216; +0,00028423]**.

Su r3, la variante a eventi passa da **0,42331731 a 0,42083312**. Non viene quindi estesa a un nuovo training end-to-end sulla base di questo risultato. La variante a lag aggiunge +0,00049332 al backbone, ma il suo intervallo **[−0,00008515; +0,00108700]** include zero. Sceglierla oggi come vincitrice sarebbe una scelta successiva a V2: resta un controllo diagnostico, senza promozione.

## Letteratura e novità rispetto al codice esistente

Il preprint [Event History Over Scale, ottobre 2026](https://arxiv.org/abs/2610.02917) studia piccoli transformer su cronologie di messaggi **L3 reali**, con un'estensione di contesto lento. Il lavoro suggerisce di valutare l'informazione conservata dalla rappresentazione, oltre alla dimensione della rete. Tuttavia qui non abbiamo quegli stessi messaggi L3: non possiamo ricostruire identità degli ordini, tipi e sequenze di eventi mancanti da snapshot aggregati. Questo esperimento è un adattamento che conserva stati latenti ai cambi di quotazione osservati; **non è una replica di MBOFormer**, e i suoi risultati di macro-F1 o latenza non si trasferiscono a questa gara.

[A Clockwork RNN](https://proceedings.mlr.press/v32/koutnik14.html) motiva la distinzione tra tempi di aggiornamento diversi. Il nostro test usa tale idea come confronto fra due campionamenti della memoria; non implementa la rete Clockwork del paper.

La ricognizione di `common.py` e dei log ha trovato già implementati `evt`/`evu`, EMA `sxev`, `hskip`, Hawkes, `qage`, `qimb`, `PATH`, `SIG`, TCN e transformer a righe. La modifica provata è diversa: **retrieval con pesi dipendenti dal contenuto di otto stati individuali passati**, anziché un unico stato event-GRU o una media EMA. Il controllo a lag usa esattamente gli stessi parametri e lo stesso operatore di attenzione.

## Esperimento effettivamente eseguito

- Backbone congelato: `runs/LE8TM_s700_last.pt`, hash verificato contro la cache del round2; documentato come solo Train, `vrep=0`, `kd=0`, checkpoint finale fisso. Nessun teacher di distillazione entra nel test.
- Stessi 512 Train, 624 V1-fit e 312 V1-select della cache `research_round2/joint_head`. Le 400 sequenze hold sono escluse dal fit. Non vengono estratte feature nuove di V2 durante training o selezione.
- Si conservano gli anchor originari: 160 righe per sequenza, pesi per preservare la metrica globale; V1-fit pesa ×3. Il campionamento Train PPS senza reinserimento conserva la correzione approssimata già dichiarata nel round2.
- PCA32 sugli hidden192: media, deviazione ed eigensistema stimati esclusivamente sugli anchor delle 512 sequenze Train. Il modello riceve anche l'hidden corrente completo e il regime.
- Memoria eventi: ultimi otto stati alle righe con `x110 < -5`, a tempo minore o uguale all'anchor. Include l'evento corrente quando presente. Memoria a righe: lag `[0,1,2,4,8,16,32,64]`. Entrambe includono l'età causale, mascherano slot ancora assenti e si azzerano per sequenza.
- Query32 dallo stato corrente; key/value32 dai token PCA e dall'età; posizione appresa per gli otto slot. Il contesto passa in un MLP residuale che modifica i 30 logit del decoder originale. L'ultimo strato è inizializzato a zero: tutte le varianti partono dalle stesse previsioni.
- Capacità: 25.094 parametri sia per eventi sia per lag; MLP corrente 25.454, circa 1,4% in più.
- Due semi, 73103 e 74103; AdamW lr0,001, weight decay0,1, batch4096; medesime permutazioni per seme. Loss: Pearson pesata, MSE pesato, CE ordinaria e regolarizzazione del residuo. Decoder Bayes del backbone conservato.
- Epoche candidate `0/1/2/4/8/12/20`, miscela con originale `0/0,1/0,25/0,5/1`. Si sceglie su V1-select la media dei due semi: eventi e lag epoca4/peso0,25; MLP epoca8/peso0,25.
- `selection_lock.json` salva scelte e hash prima della verifica V2. Regime causale stimato dalle prime99 righe: zero discrepanze su V1, due su V2 rispetto alle unità dei target usate solo per i riepiloghi diagnostici.

Il risultato non isola la sola nozione di “tempo evento”: otto eventi possono coprire un intervallo di righe diverso da lag0..64. Il confronto misura precisamente le due memorie descritte. Non conclude che ogni finestra più lunga, ogni memoria a eventi o ogni architettura end-to-end sia inferiore.

## Verifiche e limiti

La verifica finale comprende **1.759.996 righe valutate**. Metrica: clip di target e predizioni ±2, peso abs(target clippato), Pearson globale per target, media dei due target. Gli intervalli usano 3.000 bootstrap accoppiati di intere sequenze. V2 è stata consultata storicamente dal progetto: non è un test mai visto né uno split temporale. Gli intervalli non correggono la ricerca multipla o la variabilità fra backbone.

`verify.py` verifica memoria batch contro un'implementazione streaming indipendente, causalità mediante perturbazione del futuro, reset e parità della metrica: **errore zero** per questi controlli. Tutte le cache sono finite. La proiezione PCA degli anchor differisce al massimo di0,001884 rispetto alla moltiplicazione NumPy della precedente cache hidden; è una differenza numerica di estrazione condivisa dai due tipi di memoria. La metrica del backbone nativo e quella ricostruita dai logit quantizzati concordano su V2 entro circa5e−14.

Due problemi di ingegneria sono registrati, senza modifiche di modello:

1. Il primo avvio dell'evaluator importava il `train.py` della root: si è fermato nel parser **prima di caricare V2**. È stato corretto l'ordine dei percorsi.
2. Dopo l'inferenza V2 completa e il salvataggio dei momenti, la scrittura delle predizioni ha trovato una collisione fra il nome `row` del controllo e quello degli indici. Il solo campo indice è stato corretto in `row_index`. **Punteggi e bootstrap sono stati ricostruiti dai momenti già salvati, senza una seconda inferenza o nuove scelte.** `recover_results.py` documenta il recupero. L'archivio delle predizioni complete non è stato rigenerato; momenti e checkpoint sono disponibili.

Estrazione36,7secondi, training delle sei teste21,3secondi; picco GPU del training937MB. La cache occupa248MB e la cartella circa241MiB. Nessun noleggio aggiuntivo, nessuna modifica ai file di produzione o agli esperimenti aperti dell'utente.

## Artefatti

- `protocol.json`, `selection_lock.json`: ipotesi, controlli, griglie e congelamento.
- `extract.py`, `projection.npz`, `memory.npy`, `ages.npy`, `valid.npy`, `cache_ready.json`: estrazione e memorie train/V1.
- `train.py`, `selection.json`, `selected.pt`, `tune_predictions.npz`: sei teste realmente allenate e scelta V1.
- `evaluate.py`, `recover_results.py`, `full_v2_moments.npz`, `full_v2_results.json`: conferma completa e recupero trasparente.
- `verify.py`, `verification.json`: controlli causali e numerici.

I trainer scrivono nelle cartelle esistenti; per leggere e verificare i risultati non occorre rieseguire il training. `evaluate.py` rifiuta una seconda esecuzione quando il risultato finale esiste.
