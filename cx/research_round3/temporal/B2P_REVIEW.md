# Revisione indipendente del filone global_correlation

Revisione in sola lettura dei sorgenti di training, svolta dopo aver concluso il test temporale. Nessun sorgente dei job attivi modificato.

## Esito

Non sono stati trovati errori materiali di normalizzazione o differenze involontarie rispetto al controllo fine-tuning. L'ipotesi merita la verifica fuori fitting: il vantaggio V1 resta una selezione, non prova di incremento finale.

## Formula

Indicando con `s=W/N` la massa media per riga, `vp,vy` le varianze pesate e `rho` la correlazione, la pseudo-loss implementata produce per target il gradiente

`w/(N*s) * [rho*(p-mp)/vp - (y-my)/sqrt(vp*vy)]`.

È la derivata di `-rho` quando i momenti sono quelli globali correnti, i pesi sono fissi e i floor numerici delle varianze non sono attivi. La media dei due target introduce correttamente il fattore1/2. La normalizzazione usa la massa della popolazione, non quella del minibatch corrente. Il test esistente confronta anche partizioni di lunghezze diverse, pesi zero e predizioni clippate; l'errore float64 registrato è6,94e−17.

`raw_moments` riceve target già clippati dai chiamanti; `population_loss` clippa le predizioni prima della derivata. I momenti e i pesi sono staccati dal grafo. Aggiornare lo sketch dopo il backward, prima dello step, mantiene le statistiche del batch precedente durante la valutazione della loss corrente.

## Controllo sperimentale

- `train.py` conserva gli stessi624 ID V1-fit e312 ID V1-tune disgiunti del controllo, seed81103, ordine delle sequenze, batch8, TBPTT1000, tre epoche, warmup99 a peso zero, AdamW e OneCycle.
- `control.data_loss - wcorr_loss + sketch.loss` sostituisce soltanto il termine Pearson; MSE e CE restano identici.
- La replica `train_extended.py` usa il checkpoint800 e seed91103, con gli stessi ID e calendario della replica ordinaria. Epoca3 e alpha0,001 sono fissati prima della replica.
- I log di entrambi i checkpoint indicano `kd=0`, `vrep=0`, `init=''`, `look=''`, `subset=''`; la dicitura nominale `addvalid=v1` con vrep0 non aggiunge Valid al pool.
- La cache baseline del primo stadio è riferita al solo source700 immutabile; la replica usa un namespace derivato dal SHA del source800. Nessun riuso accidentale della baseline700 su800 rilevato.
- `common.splits()['v1']` è ordinato: il refit di tutta V1 nella replica ordinaria e in B2P ha gli stessi ID nello stesso ordine iniziale.

## Limiti da mantenere nel rapporto

1. La popolazione di training usa `abs(y)*(.1+mask)`. Quindi anche con momenti esatti la loss corrisponde alla **correlazione globale della ricetta di training**, non alla sola popolazione mascherata della metrica di gara.
2. Con EMA, parametri aggiornati fra batch e stato TBPTT portato da parametri precedenti, il training resta approssimato. Il test algebrico non dimostra un gradiente globale esatto durante SGD. I docstring già distinguono correttamente i due casi.
3. Il passaggio al source800 misura stabilità rispetto a un altro backbone iniziale, su **medesima V1**. Non costituisce una nuova partizione di test indipendente.
4. Il caching baseline potrebbe in futuro includere anche hash degli ID tune e dell'evaluator. Nel protocollo attuale gli ID sono invariati, quindi la chiave limitata al source non altera i risultati.
5. Quando `--all-v1` include V1-tune nel refit, i successivi score V1 sono in-sample diagnostici. Il checkpoint epoca3 deve restare fissato senza nuove selezioni; il codice corrente lo fa.

Riferimento primario verificato: [B2P-Corr, arXiv2610.38171v2](https://arxiv.org/abs/2610.38171), revisione31ottobre2026. La variante qui implementata è un'estensione pesata e clippata ispirata al metodo, con refresh completo per epoca; non è una replica letterale di tutti gli esperimenti del paper.
