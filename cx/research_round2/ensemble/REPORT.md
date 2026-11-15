# Nuovo esperimento: ensemble condizionato sulle previsioni

**Implementato, allenato e valutato un nuovo readout causale.** Il peso di LRU e TCN rispetto a minGRU dipende dalla confidenza e dal disaccordo delle famiglie. Su V2 migliora il controllo statico forte di **+0,000284**, ma la verifica con gli stessi pesi sul train-holdout non conferma la robustezza. Il candidato completo è salvato; non è stato promosso nel teacher o nella submission.

## Risultati misurati

| Giudice | Controllo statico forte | Nuovo readout condizionato | Delta | IC95% accoppiato per sequenza |
|---|---:|---:|---:|---|
| V2, maschera vera, metrica ufficiale locale | 0,69077717 | **0,69106080** | +0,00028362 | [−0,00012155; +0,00073225] |
| Train hold400, tutte le righe dopo warm-up | 0,46697147 | 0,46705832 | +0,00008684 | [−0,00063220; +0,00079810] |
| Train hold400, pesi train_pm | 0,62631495 | 0,62572638 | **−0,00058857** | [−0,00139412; +0,00003310] |

Le ultime due righe sono diagnostiche: manca la vera maschera `is_scored` del train, quindi non sono punteggi ufficiali della gara. Nessun coefficiente o scelta è stato cambiato dopo V2: `train_holdout_results.json` registra SHA256 del readout fisso.

Su V2 il minGRU×8 da solo vale **0,69033866**, LRU×3 **0,68957328**, TCN×1 **0,68818270**. Il teacher ETT storico pulito vale **0,69013004** (confronto descrittivo, non usato per scegliere). Il candidato supera minGRU×8 di +0,00072214, ma tale confronto include la diversità delle famiglie e la calibrazione: il vantaggio nuovo da giudicare è quello contro lo statico forte.

Delta condizionato−statico su V2: t0 **−0,00024342**, t1 **+0,00081067**. Per regime, media dei target: r0 −0,00009450; r1 +0,00064871; r2 +0,00007063; r3 +0,00082262. Queste diagnosi non sono state usate per ritagliare un candidato a posteriori.

## Che cosa è nuovo e come è stato allenato

Famiglie prefissate: otto LE8T (semi 300..1000), tre LE8LRUT (96/197/300), un LE8TCNT (96), tutte train-only. Si usa la media interna di ciascuna famiglia, mantenendo sei numeri per riga: tre famiglie × due target.

Il controllo è forte: fra 11 possibilità sceglie su V1 una regressione WLS per regime che combina **tutte e sei le previsioni dei due target**, più un'intercetta. Ridge 0,1 verso l'identità minGRU. Non solo una media uniforme: include un cross-mixing ottimizzato dei target e una calibrazione per regime. L'esperimento storico `coupling_sweep.py` aveva già provato un semplice cross-mixing; qui è parte del controllo, non rivendicato come novità.

Il nuovo readout aggiunge:

```
p_cond[t] = p_static[t]
            + (p_LRU[t] − p_minGRU[t]) * gate_LRU,t(z)
            + (p_TCN[t] − p_minGRU[t]) * gate_TCN,t(z)
```

I gate sono lineari in feature standardizzate e limitate a ±5; i coefficienti sono regressioni WLS del residuo, con prior zero e ridge diagonale proporzionale al secondo momento del design. Le interazioni si annullano quando le famiglie concordano. Sono consentiti pesi firmati: è un readout condizionato, non una miscela convessa softmax.

Le 13 scelte dinamiche prefissate comprendono identità, confidenza, contesto e combinazione, con ridge 0,1/1/10/100. Le feature di confidenza sono: ampiezza assoluta della media delle famiglie; deviazione standard fra famiglie; disaccordo relativo; frazione con segno discordante; differenza assoluta fra le medie dei due target. Il contesto comprende log dell'età della quotazione i0 e tasso di eventi EMA256/2048. **Vince confidenza, ridge1**: l'età e l'attività non sono selezionate. Non si usano cluster c1 o etichette di sottoperiodo. Il vecchio `reliability_gate.py` riduceva globalmente la media in base alla dispersione; qui si apprendono interazioni direzionali fra famiglie contro un controllo statico già ottimizzato.

V1 è divisa con RandomState19473 in **624 sequenze di fit e 312 di selezione**. Prima si seleziona lo statico, poi il residuo condizionato contro quello statico. La scelta viene scritta in `selection_lock.json` **prima di calcolare V2**. I parametri scelti sono riaddestrati su V1 intera (936 sequenze), poi valutati su V2 (937). Nessun nuovo training dei backbone, nessuna scelta target-specifica dopo V2.

## Causalità, provenienza e limiti

Regime stimato dalle prime 99 righe con `runs/regime_clf.npz`. I gate usano solo previsioni correnti di modelli causali; le feature di contesto testate usano soli prefissi. Tutto lo stato si azzera a ogni sequenza. Le maschere entrano nel fit/score offline, mai nel readout streaming.

La metrica è Pearson globale sui passi mascherati, clip sia y sia p a ±2, peso `abs(clipped y)`, media dei due target. Gli split riproducono `common.splits()`: sono casuali per sequenza, non temporali. Bootstrap3000 accoppiato su intere sequenze, condizionato alla scelta congelata su V1; nessuna correzione per l'intera ricerca storica o variabilità del training.

Per il train hold400, `train.py` inizializza `fit=sp['fit']`; i recipe delle famiglie non sovrascrivono il subset. I log originali disponibili LE8LRUT_s96 e LE8TCNT_s96 confermano `subset=''`, KD=0 e vrep=0. I recipe `queue_lab.sh`/`job_swap.sh` e i registri documentano gli altri semi; alcuni log remoti originali sono assenti, perciò non esiste una prova tramite manifest immutabili per ogni training. I cache `h` sono salvati nell'ordine sorted `common.splits()['hold']` da `eval_mix.py`. Gli ausiliari possono aver visto feature del train per decodifica/regime, ma non si rifitta nulla con le etichette hold400. Sia V2 sia hold400 sono stati consultati in ricerca storica: esclusi dal fit corrente, ma non test finali intatti.

La verifica hold400 con pesi fissati non sostiene la promozione del gate. Rimane un esperimento concreto con lieve guadagno locale, non una soluzione da +0,00646 o una prova di leaderboard. Dodici backbone sono adatti prima a ricerca sul teacher: il costo CPU completo e la distillazione non sono stati verificati.

## File pronti

- `readout_v1.json`: **candidato completo allenato su V1**, statico + gate; `readout_v1.sha256` ne fissa l'identità.
- `static_control_v1.json`: stesso statico forte senza gate; `static_weights_v1.csv` rende leggibili tutti i coefficienti.
- `causal_readout.py`: riferimento **standalone NumPy** che carica i pesi e produce due uscite. Riceve le tre previsioni di famiglia; i backbone restano esterni. Chiamare `update()` su tutte le righe e `reset()` per ogni sequenza.
- `run_conditional_ensemble.py`: riproduce selezione, fit, score e bootstrap; usa soltanto CPU e cache esistenti.
- `confirm_train_holdout.py`: applica **senza modifiche** i pesi congelati a hold400.
- `results.json`, `train_holdout_results.json`, `ett_reference.json`: risultati completi.
- `sequence_moments.npz`, `train_holdout_moments.npz`: momenti globali per sequenza e split per audit/bootstrap.
- `verify_readout.py`, `verification.json`: equivalenza batch/singola riga e streaming **errore0**, fixture di predizioni reali **errore0**, replay del prefisso dopo reset identico; tre sequenze ×500righe e dati sintetici in tutti i quattro regimi. Il contesto concorda con l'implementazione batch entro1,7e−7 dovuto al float32.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python run_conditional_ensemble.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python confirm_train_holdout.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /venv/main/bin/python verify_readout.py
```

Screen iniziale: circa66secondi CPU; conferma hold400: circa7secondi. Nessuna GPU o noleggio aggiuntivo; nessun file preesistente modificato.
