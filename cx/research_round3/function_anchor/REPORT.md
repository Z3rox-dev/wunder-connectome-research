# Conservare le distribuzioni del parent durante il fine-tuning

**La migliore ricetta KL ottiene0,699628 su V1-tune, ma supera L2-SP solo di0,000089: sotto la soglia0,0002 fissata prima del test. Non è stata promossa a nuova V2 e non è stata scelta una variante usando V2.**

La prova è ispirata a [Learning without Forgetting, Li e Hoiem](https://arxiv.org/abs/1606.09282): trattenere informazione del modello originale mentre lo si adatta ai nuovi dati. Qui il task resta invariato e cambia il periodo dei dati; non si riproduce il benchmark visivo del paper. Nel progetto la distillazione delle due uscite numeriche esiste già. Il contrasto nuovo usa le distribuzioni dei15bin del medesimo parent congelato, senza caricare cache teacher storiche.

Parent: `LE8TM_s700_last.pt`, Train-only. Nuovo fitting su624V1, selezione sulle312V1 restanti, con tutti i punti valutabili. Tre training a epoca3 fissa, stesso seme81103, ordine dei batch, chunk1000, AdamW, scheduler, decoder e loss CE+Pearson+.1MSE del controllo originario. L'aggiunta è un vincolo sul parent congelato:

| Ricetta | Score V1-tune, epoca3 |
|---|---:|
| Fine-tuning completo, controllo esistente | 0,69873326 |
| Head-only, controllo esistente | 0,69890215 |
| L2-SP0,01, controllo esistente | 0,69953830 |
| Parent MSE sulle due uscite, coefficiente30 | 0,69902947 |
| Parent KL sui logits, T2, coefficiente1 | **0,69962758** |
| Parent KL sui logits, T2, coefficiente10 | 0,69921695 |

La KL è `KL(q_parent || p_student)` moltiplicata perT², con temperatura2. Il parent è in `eval`, ha gradienti disabilitati e stato causale separato; viene verificato bitwise immutato a ogni epoca. Entrambi i modelli vedono solo la stessa storia passata. Non ci sono nuove operazioni in inferenza.

**Limite del confronto:** la KL pesa le righe con `.1+mask` e somma i due target; il controllo MSE usa `abs(y)*(.1+mask)` e normalizza la massa congiunta. Quindi il delta KL−MSE non identifica il solo effetto del tipo di vincolo. Era previsto un ulteriore controllo MSE con pesi identici prima di un'eventuale conferma V2, ma la soglia di avanzamento rispetto al migliore controllo esistente non è stata raggiunta. Non si trasforma questo screening in una prova di superiorità generale della KL.

La verifica matematica controlla loss e gradienti a previsioni identiche, pesi nulli e, nella review indipendente, previsioni diverse contro formule analitiche. Picco memoria allocata circa334MiB per run. I tre training sono terminati; nessun noleggio o file di produzione modificato.

Artefatti: `experiment.py`, `protocol.json`, `results.json`, `REVIEW.md`, `s700_mse30/`, `s700_kl1/`, `s700_kl10/`. Le copie dei checkpoint e i manifest permettono di ripetere il confronto; nessun dato V2 è stato letto da questo esperimento.
