# Portabilità CPU del candidato loss globale + anchor

**Il checkpoint si esporta con gli strumenti esistenti, senza cambiare architettura o kernel, e ha lo stesso costo del modello sorgente. La verifica di parità stretta non passa per pochi outlier già presenti nel sorgente.** Non è stata creata una submission e il candidato non è promosso da questa prova.

Checkpoint esaminato: `global_correlation/alpha_0.001_anchor0.01_s81103_LE8TM_s700_last/epoch3.pt`. Riferimento: `runs/LE8TM_s700_last.pt`. Configurazione e forme di tutti i tensori coincidono: minGRU-H192 a due strati, Unmix1, sside48, hier128 e testa a15 classi. Loss e anchor cambiano i pesi durante il training e **non aggiungono operazioni a inferenza**.

## Export e costo relativo

È stato usato `cmg.pack.pack16x` senza modifiche. La sorgente invariata `cmg/mgu16x.c` è stata copiata e compilata nella cartella di ricerca con AVX2/FMA/F16C; nessun file di produzione è stato toccato. Entrambi gli export hanno10.606 scalari float32 e445.184 elementi di matrice float16: **932.792 byte** di pesi, stesso header e identico stato di esecuzione.

Benchmark locale: un thread, affinità CPU31, quattro prefissi Train da1.000 righe, reset a ogni sequenza, nove coppie intercalate invertendo l'ordine. Include il wrapper Python/ctypes e il modello singolo.

| Modello | Mediana µs/riga | Min–max delle nove prove |
|---|---:|---:|
| Sorgente | 20,82 | 20,63–29,43 |
| Candidato | 20,69 | 19,73–21,11 |

Rapporto appaiato mediano candidato/sorgente: **0,996**. La variazione è compatibile con il rumore del benchmark: non si rivendica un'accelerazione. Non comprende routing, ensemble completo, caricamento o scorer della gara; non dimostra il limite60 minuti su un server diverso.

## Parità e reset: risultato effettivo

Riferimento PyTorch CPU float32, senza GPU né autocast; C usa matrici float16 e aritmetica AVX2. Le tolleranze sono state scritte prima dell'esecuzione e non sono state allargate dopo il risultato: max errore C/PyTorch<.01, L2 relativo<.005, PyTorch batch/stream<.001, reset esatto.

| Controllo su4.000 righe | Sorgente | Candidato |
|---|---:|---:|
| C contro PyTorch streaming, max assoluto | 0,030173 | 0,023166 |
| C contro PyTorch streaming, RMSE | 0,000573 | 0,000476 |
| C contro PyTorch streaming, L2 relativo | 0,000914 | 0,000773 |
| PyTorch batch contro streaming, max | 0,020719 | 0,010883 |
| Reset C / reset PyTorch | 0 /0 | 0 /0 |

Gli outlier si trovano **dopo** il warm-up. Su3.604 righe postwarmup, entrambi i modelli hanno tre righe con errore C/PyTorch>.01. Quantili sugli errori delle due uscite:

| Quantile postwarmup | Sorgente | Candidato |
|---|---:|---:|
| p99 | 0,000987 | 0,000859 |
| p99,9 | 0,004844 | 0,003794 |

Lo script principale restituisce quindi un'asserzione fallita dopo aver salvato tutti i risultati. Questo fallimento è conservato, non nascosto né trasformato in un PASS.

## Diagnosi circoscritta

Il confronto diretto del front-end trova raw input e differenze identici, mentre le feature Unmix differiscono: piccoli arrotondamenti nel calcolo vettoriale cambiano talvolta il componente scelto dal **one-hot del massimo cambiamento**, generando differenze discrete fino a1. I buffer Unmix sono identici fra sorgente e candidato: il fenomeno non è introdotto dal nuovo fine-tuning.

Una prova controllata alimenta a PyTorch batch e streaming le **stesse feature già calcolate**, mantenendo tutti i pesi. Il massimo errore batch/stream scende a **7,68e−5** per il sorgente e **5,33e−5** per il candidato. Questo localizza la parte dominante della discrepanza PyTorch nel front-end Unmix. Le differenze C/PyTorch includono inoltre quantizzazione dei pesi e approssimazioni numeriche del kernel; non si attribuisce senza ulteriore verifica ogni singolo outlier C alla stessa causa.

Solo per la diagnosi, successiva al benchmark, sono stati letti i target dei medesimi quattro prefissi Train. Il passaggio PyTorch→C cambia il delta candidato−sorgente della Pearson pesata di **−0,00002666** usando tutte le righe postwarmup, e di **+0,00001335** aggiungendo i pesi `train_pm`. Sono dati del periodo di training, quattro sequenze e nessuna vera maschera Train: **non sono score ufficiali né prove di miglioramento del candidato**. Dicono soltanto che, in questi prefissi, i rari outlier non ribaltano la differenza complessiva fra le due implementazioni.

La diagnosi si ferma qui, senza cambiare kernel, architettura o definizione delle feature. La portabilità strutturale e l'assenza di costo aggiuntivo sono dimostrate; una certificazione numerica della submission completa richiederebbe una verifica distinta sul pacchetto finale. Non è stata misurata in questa prova la parità rispetto alla valutazione GPU BF16.

## Artefatti

- [Script export/parità/benchmark](/workspace/cx/research_round3/runtime/check_cpu.py).
- [Protocollo e risultati completi](/workspace/cx/research_round3/runtime/combo_s81103_epoch3/results.json).
- [Diagnosi Unmix](/workspace/cx/research_round3/runtime/combo_s81103_epoch3/outlier_diagnostic.json).
- [Replay a feature identiche e score diagnostici](/workspace/cx/research_round3/runtime/combo_s81103_epoch3/diagnostic_score_and_replay.json).
- `combo_s81103_epoch3/source_weights.npz` e `candidate_weights.npz`: export realmente prodotti.
- `combo_s81103_epoch3/mgu16x.c` e `mgu16x_avx2.so`: sorgente invariata e binario locale, con hash e comando di compilazione nei risultati.

Nessuna lettura di V2, nessun training, nessuna GPU, nessun noleggio aggiuntivo.
