# Correlazione globale e regolarizzazione verso il modello iniziale

Questa cartella contiene una nuova loss realmente usata nel fine-tuning dell'intera rete, controlli matematici e checkpoint addestrati. Il confronto finale fuori fitting è nella cartella `../confirmation/`; i valori V1 sotto sono selezione e replica sullo stesso giudice, non leaderboard.

## Ipotesi e implementazione

[B2P-Corr (Yan et al., ottobre 2026)](https://arxiv.org/abs/2610.38171) separa la stima dei momenti globali dalla differenziazione della correlazione. Qui si estende il principio a pesi diversi per target, clipping e sequenze LOB: sei momenti grezzi per target (`w`, `wy`, `wp`, `wy²`, `wp²`, `wyp`), normalizzati per il numero di righe, sono inizializzati sull'intero fitting e seguiti con EMA. I momenti sono ricalcolati su tutto il fitting a ogni epoca. Questa è un'estensione specifica, non una replica letterale del paper.

Con momenti globali correnti esatti, il gradiente della pseudo-loss coincide con quello della correlazione pesata. La verifica float64 produce errore massimo **6,94e-17**, anche sommando blocchi di lunghezze diverse. Il peso di un target zero e il gradiente oltre il clipping sono nulli. Durante SGD i momenti e gli stati TBPTT sono approssimati: **non** si rivendica un gradiente esatto dell'intero dataset a ogni aggiornamento.

Il percorso storico `gmom` usa EMA delle medie ma mantiene la normalizzazione del blocco; questa prova include anche varianze/covarianza globali e normalizzazione per massa della popolazione. Seguendo momenti grezzi si conserva anche la variazione delle medie fra blocchi.

## Controllo equivalente

Sorgente `LE8TM_s700_last.pt`, Train-only, senza KD. Stesse624 sequenze V1-fit e312 V1-tune dell'esperimento L2-SP; stessi batch8, ordine, seed81103, tre epoche, chunks1000, AdamW2e-4/wd.01 e OneCycle. Si sostituisce soltanto il termine Pearson; CE15 e MSE pesata restano identiche. `m1/m0` e trasformazioni ausiliarie del checkpoint sono congelati.

I pesi di training sono `abs(clip(y))*[.1+valid_m]`, con warm-up99 a zero. La popolazione della loss comprende quindi il floor0,1 del controllo; lo score usa solo la maschera vera. L'implementazione non introduce label o momenti globali nell'inferenza: cambia esclusivamente il training.

Griglia prefissata EMA alpha=.001/.01. V1 seleziona .001 ed epoca3: **.69949461**, contro **.69873326** del fine-tuning ordinario. Alpha=.01 dà .69948128, molto vicino. La scelta viene fissata prima della replica sul backbone distinto `LE8TM_s800_last.pt`, seed91103, epoca3 obbligatoria, dove ottiene **.69731263** contro **.69646217**.

## Combinazione con L2-SP e controllo della sola testa

La prova parallela di [L2-SP](https://proceedings.mlr.press/v80/li18a.html) seleziona lambda=.01. Prima di qualsiasi nuova lettura V2 è stata registrata la combinazione di questa penalità con alpha=.001 della loss globale. La penalità è `lambda/2 * sum((theta-theta_source)^2)` sui parametri del corpo, con AdamW invariato; la testa resta libera.

| Ricetta, epoca3 | Parent700, V1-tune | Parent800, stessa V1-tune |
|---|---:|---:|
| Fine-tuning completo ordinario | .69873326 | .69646217 |
| Solo testa | .69890215 | .69691822 |
| L2-SP | .69953830 | .69746205 |
| Loss globale | .69949461 | .69731263 |
| **Loss globale + L2-SP** | **.69973021** | **.69785543** |

Il vantaggio combinato contro il controllo più forte sui singoli modelli, solo testa, è **+.00082806 / +.00093721**. La replica cambia il backbone di partenza e l'ordine di training, **non** il dataset di valutazione: non è una seconda conferma su dati nuovi. Gli intervalli V1 non devono essere letti come prova finale dopo la selezione.

L'evaluator separato media le previsioni reali dei due parenti; non fa la media dei loro punteggi. Sul V1-tune completo la coppia combinata vale **.69992622**, contro **.69920969** della coppia head-only. La scelta della miscela col teacher statico è un problema diverso: B2P da solo ha il migliore blend V1, mentre full-FT ha il migliore blend fra i controlli. Questi confronti restano distinti nel protocollo finale.

## Conferma prevista prima di V2

La famiglia primaria viene scelta dalla correlazione della coppia su V1-tune; il controllo primario è il migliore fra originale, full-FT e head-only. I coefficienti di miscela col teacher statico sono fissati su V1-tune con la stessa griglia per tutti. Solo successivamente si riaddestrano i modelli scelti su tutta V1, con iperparametri ed epoca già fissi, e si congelano i checkpoint finali.

Un'estensione registrata dopo V1 e prima di V2 aggiunge il controllo ensemble full-FT e l'endpoint teacher B2P, per evitare un confronto contro una baseline debole. Il lock primario resta immutato. I punteggi V1 calcolati durante il refit936 sono in-sample e non cambiano la scelta dell'epoca o della miscela.

## File

- `global_loss.py`: gradiente pesato e sketch.
- `verify_gradient.py`, `gradient_verification.json`: identità matematica e gradienti a peso zero/clipping.
- `train.py`: prima griglia, trainer isolato.
- `train_extended.py`: replica su altro parent, combinazione e refit di tutta V1 a epoca fissa.
- `replication_protocol.json`, `combination_protocol.json`: scelte precedenti alle rispettive prove.
- `stage1_results.json`: numeri V1 dei cinque bracci, entrambi i parenti.
- Cartelle `alpha_*`: manifest, hash, history, momenti iniziali e checkpoint reali per epoca.
- `../confirmation/matched_finetune/`: lock e verifica esterna comune a questo filone e L2-SP.

Nessuna nuova architettura a inferenza, nuovo noleggio o modifica ai sorgenti di produzione. Le limitazioni di provenienza degli ausiliari legacy e il riuso storico di V1/V2 sono conservati nei manifest. La verifica CPU separata in `../runtime/` distingue compatibilità dell'export, costo misurato e discrepanze numeriche preesistenti di Unmix.
