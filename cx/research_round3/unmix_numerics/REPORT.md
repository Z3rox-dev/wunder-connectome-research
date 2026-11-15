# Unmix: stabilità del front-end fra batch e streaming

**La variante isolata elimina i grandi outlier osservati nel confronto C/PyTorch sui dati provati. Non è stata misurata una variazione di punteggio e nessun file di produzione è stato modificato.**

La funzione originale calcola due proiezioni float32 e poi le sottrae. Vicino a un pareggio, l'arrotondamento può cambiare l'indice del massimo e quindi una feature discreta di ampiezza1. La variante usa float64 soltanto per le piccole spline e proiezioni Unmix e calcola la differenza prima della proiezione: `ds = W @ (g(x) - g(prev))`. Pesi della rete, encoder, ricorrenza, decoder e matrici float16 del kernel rimangono invariati.

La prima revisione indipendente ha rilevato che gli estremi Python delle spline non coincidevano esattamente con quelli float32 dell'header C. La versione2 canonizza entrambi a quegli stessi valori prima dei calcoli float64. La versione1, i protocolli e i risultati originali sono conservati in `v1/`; `revision_v2.json` documenta il motivo della correzione. Non sono stati usati score o target per scegliere questa modifica.

## Risultati

| Controllo | Originale | Variante stabile |
|---|---:|---:|
| Sorgente700: max C/PyTorch streaming,4000 righe | 0,030173 | 0,000571 |
| Candidato combinato: max C/PyTorch streaming,4000 righe | 0,023166 | 0,001431 |
| STETT96: max C/PyTorch a blocchi1000,80000 righe | 0,019417 | 0,000739 |
| STETT96: righe con errore>0,01 nello stesso confronto | 12 | 0 |

Sul percorso riga per riga dello student, l'errore massimo C/PyTorch è0,000735 e il reset è esatto. Le quattro sequenze sono lunghe20000 righe e includono lo stato `sx=256,2048`, assente nei primi due modelli.

Una replica su32000 ulteriori righe reali dà zero disaccordi nel one-hot e max errore delle feature3,58e−7. La verifica indipendente su50000 casi, con input invariati, cambi casuali, saturazioni, vicinanze ai nodi delle spline e quasi-pareggi, dà zero disaccordi nel one-hot e max2,38e−7. Con input invariati le componenti differenza/one-hot/dominanza sono esattamente nulle. Sono controlli campionari, non una prova matematica di identità per qualsiasi float.

**Resta un test fallito:** nel confronto PyTorch full-batch20000 contro streaming dello student, il massimo è0,001473, oltre la tolleranza0,001 dichiarata prima del test. Con chunk127 è5,07e−6. Non abbiamo allargato la soglia né attribuito senza isolamento quel residuo a una specifica operazione. Il successivo controllo con chunk1000, usato nei valutatori della ricerca, confronta direttamente con il C e passa sotto0,001. Il risultato completo di `verify_student.py` resta `passed=false`.

Il benchmark misura un singolo modello, con wrapper Python, un thread e ordine delle prove alternato. L'aumento relativo osservato è dell'ordine di pochi punti percentuali e varia con il carico condiviso. Non rappresenta il runtime dell'ensemble completo o del server della gara. I valori delle singole prove sono conservati nei JSON, senza selezionare il più favorevole.

## Causalità, stato ed export

La funzione C legge la riga precedente prima che il normale aggiornamento la sovrascriva; alla prima riga imposta differenza nulla. Il vecchio spazio `sprev` resta allocato ma inutilizzato: dimensione e disposizione dello stato non cambiano. I reset e la causalità sono stati verificati; non vengono usate righe future.

Il kernel multi-modello conserva il vincolo preesistente di condividere il front-end fra membri compatibili. Questi test usano istanze a un modello; non certificano automaticamente il kernel della submission a40bin, il routing o qualsiasi ensemble. La modifica cambia alcune vecchie previsioni vicino ai pareggi, perciò richiede una verifica del pacchetto effettivo prima dell'integrazione. Il codice attuale è una proposta di ricerca rieseguibile.

La [documentazione PyTorch sulla precisione numerica](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html) spiega perché operazioni a blocchi e su elementi singoli non sono necessariamente identiche in virgola mobile; la localizzazione in Unmix e i numeri qui riportati provengono dai nostri test.

## Artefatti e riproduzione

- `probe.py`: versione PyTorch, generazione della copia C, test iniziale e benchmark.
- `verify_student.py`: replica su80.000 righe con contesto lento.
- `check_chunks.py`: confronto originale/stabile con chunk1000.
- `fuzz.py`: verifica indipendente delle feature; hash espliciti del codice e del binario.
- `protocol.json`, `results.json`, `student_protocol.json`, `student_results.json`, `chunk1000_results.json`, `fuzz_protocol.json`, `fuzz_results.json`: protocolli ed esiti integrali.

Tutti gli input sono prefissi o sequenze Train; nessuna etichetta, maschera, V1 o V2 è stata letta. Nessun addestramento, GPU o noleggio aggiuntivo per queste prove.
