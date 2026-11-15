# Trasferimento della ricetta combinata agli studenti STETT

**Il confronto preregistrato è concluso. La combinazione B2P-Corr + ancoraggio L2-SP aumenta il punteggio della coppia di studenti di 0,000275 rispetto al fine-tuning ordinario equivalente; l'intervallo include zero.** Il vantaggio rispetto agli studenti originali è 0,001224, anch'esso con intervallo che comprende zero. Il risultato suggerisce un piccolo effetto da verificare, senza sostenere una promozione o un recupero del divario di leaderboard.

## Risultati V2 congelati

Le coppie sono medie 50/50 delle **previsioni** di STETT96 e STETT197, con pesi fissati prima della valutazione. Non si tratta della media dei punteggi dei singoli modelli.

| Metodo | Studente96 | Studente197 | Coppia |
|---|---:|---:|---:|
| Checkpoint originali | 0,68989271 | 0,68825503 | 0,68973689 |
| Fine-tuning ordinario, labels-only | 0,69066145 | 0,68886539 | 0,69068603 |
| B2P-Corr + L2-SP, labels-only | 0,69110393 | 0,68941612 | **0,69096128** |

| Confronto della coppia | Δ score | IC95% per sequenza |
|---|---:|---:|
| Combinazione − fine-tuning ordinario, primario | +0,00027524 | [−0,00080063; +0,00135584] |
| Combinazione − originale | +0,00122439 | [−0,00004277; +0,00247515] |
| Fine-tuning ordinario − originale | +0,00094914 | [−0,00106957; +0,00296980] |

Un solo passaggio di inferenza sui **937 esempi V2 e 1.759.996 righe da valutare**. Metrica globale: target e previsioni clippati a ±2, peso assoluto del target clippato, vera maschera `valid_m`, esclusione delle prime99 righe, media delle due correlazioni. Intervalli da3.000 bootstrap appaiati di sequenze intere, seed112103; non si trattano le righe correlate come esempi indipendenti.

La combinazione supera il controllo su entrambi i singoli studenti (+0,00044248 e +0,00055074), ma il vantaggio della coppia è inferiore. Questa osservazione non autorizza a scegliere un singolo studente sulla V2 o a cambiare i pesi dell'ensemble.

## Diagnostica per regime, senza routing

Il classificatore dei regimi usa solo statistiche delle prime99 righe di input, senza target. Le differenze seguenti sono descrittive: nessun regime ha determinato la scelta dei checkpoint o un nuovo instradamento delle previsioni.

| Regime | Sequenze | Originale coppia | FT coppia | Combinazione coppia | Δ combinazione − FT |
|---|---:|---:|---:|---:|---:|
| r0 | 199 | 0,81466458 | 0,81690387 | 0,81601475 | −0,00088912 |
| r1 | 162 | 0,77805661 | 0,78056710 | 0,78018222 | −0,00038488 |
| r2 | 229 | 0,73454295 | 0,73903771 | 0,73903170 | −0,00000601 |
| r3 | 347 | 0,43503591 | 0,43256250 | 0,43482780 | +0,00226530 |

La regolarizzazione combinata limita la perdita del fine-tuning ordinario in r3; r0 e r1 favoriscono invece il controllo. In r3 rimane leggermente sotto la coppia originale (−0,00020811). Questo profilo non dimostra una soluzione del regime difficile.

## Ricetta e portata del confronto

Il [protocollo originale](/workspace/cx/research_round3/finetune/student_transfer_protocol.json) è stato fissato prima della conferma V2 sui parenti. Sono stati eseguiti quattro fine-tuning su tutte le936 sequenze V1: due sorgenti, due metodi, tre epoche fisse. Semi81103/91103, batch8, chunk1000, sequenze intere da20.000 righe; AdamW2e-4 con decadimento0,01, OneCycle, gradiente clippato a1. Il controllo usa Pearson per chunk +0,1 MSE pesato +somma delle due cross-entropy; pesi di riga `valid_m+.1` con warmup azzerato. La combinazione usa B2P-Corr con alpha0,001 e ancoraggio del corpo verso il checkpoint sorgente con λ0,01. Testa esclusa dall'anchor, decoder e scale sorgente fissi. Non è stato introdotto KD in nessuno dei due metodi.

Gli iperparametri non sono cambiati dopo il test dei parenti o dopo questa V2. Gli score V1 dei refit sono in-sample e sono rimasti diagnostici. Il confronto misura **fine-tuning labels-only contro fine-tuning labels-only**; non confronta la ricetta con il F-step KD30 di produzione e non isola il contributo di B2P da quello dell'anchor.

L'architettura dei checkpoint rimane mingru-H192×2, 15bin, `sx=256,2048`, `hskip=0`, con gli stessi moduli Unmix e gerarchici. Hash, forme dei tensori, configurazione, `m1/m0` e scale sono verificati. Non sono aggiunte operazioni di inferenza. Non è stato misurato qui il runtime di un pacchetto CPU esportato.

L'esecuzione di questo endpoint è stata autorizzata dopo un risultato positivo ma inconclusivo sui parenti. È quindi un **endpoint aggiuntivo condizionato alla decisione di proseguire**, sebbene ricetta e iperparametri fossero fissati prima. Inoltre V2 è stata consultata storicamente: gli intervalli sono descrittivi, non una conferma indipendente incontaminata. Il [controllo di provenienza](/workspace/cx/research_round3/finetune/student_provenance.json) documenta anche selezione storica suV1 dei membri del teacher e log mancanti per alcuni membri. Gli studenti originali hanno visto tutto il Train, incluse le400 sequenze hold: quello split non è stato usato come loro holdout.

## Integrità dell'esecuzione

Durante la fase studenti un altro processo ha modificato `cx/common.py`. Le guardie hanno interrotto i due primi tentativi combined **prima del training**. È stata recuperata una copia identica byte per byte al sorgente preregistrato, SHA256 `59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1`; il file condiviso non è stato ripristinato o modificato da questo esperimento. I controlli avevano già caricato tale versione prima della modifica. Due copie operative dei programmi puntano alla copia congelata; protocollo scientifico, originali e log dei tentativi interrotti sono conservati. [Manifest e diff della migrazione](/workspace/cx/research_round3/finetune/student_runtime_migration.json) rendono espliciti i percorsi effettivamente eseguiti.

I sei checkpoint (due originali e quattro refit) sono stati congelati prima dell'inferenza in [evaluation_lock.json](/workspace/cx/research_round3/finetune/student_transfer/evaluation_lock.json). Una verifica CPU separata ha ricalcolato tutti i punteggi globali e per regime con una formulazione normalizzata dei momenti: errore massimo **2,22e-16**. Sono verificati tutti gli hash, i936/937 ID disgiunti, il conteggio della maschera e i tensori finiti. È una verifica dei momenti salvati, senza ripetere l'inferenza V2.

I quattro training sono terminati; picco di memoria tensoriale PyTorch circa340MB per job. Le durate includono contesa sulla GPU esistente. Nessun nuovo noleggio e nessun job di questo endpoint ancora attivo.

## Artefatti

- [Risultati numerici completi](/workspace/cx/research_round3/finetune/student_transfer/v2_results.json), [momenti per sequenza](/workspace/cx/research_round3/finetune/student_transfer/v2_moments.npz), [verifica indipendente CPU](/workspace/cx/research_round3/finetune/student_transfer/verification.json).
- [Checkpoint combined96](/workspace/cx/research_round3/finetune/student_transfer/STETT_s96/combined/epoch3.pt) e [combined197](/workspace/cx/research_round3/finetune/student_transfer/STETT_s197/combined/epoch3.pt), accompagnati dai controlli `fullft/epoch3.pt` nello stesso albero.
- [Trainer congelato](/workspace/cx/research_round3/finetune/student_transfer_frozen.py), [evaluator congelato](/workspace/cx/research_round3/finetune/student_evaluate_frozen.py), [script di verifica](/workspace/cx/research_round3/finetune/student_verify.py).
