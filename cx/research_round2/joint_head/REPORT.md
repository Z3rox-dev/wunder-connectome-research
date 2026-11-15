# Nuovo esperimento: supporto congiunto dei due target sul regime r3

**Esperimento eseguito e verificato su tutte le righe valutate di V2: nessun miglioramento.** La nuova testa usa i 21 esiti congiunti in tick osservati nel solo fitting r3. È stata ottimizzata realmente su GPU con due semi, confrontata con una testa indipendente rifittata sugli stessi dati e poi valutata senza ulteriori scelte su 937 sequenze, **1.759.996 righe valutate**.

| Modello | wcorr globale V2 | wcorr r3 V2 | Δ globale sull'originale |
|---|---:|---:|---:|
| Backbone originale | 0.686612 | 0.423317 | +0.000000 |
| Controllo indipendente, α=.25 | 0.686524 | 0.422591 | -0.000089 |
| Supporto congiunto r3, α=.25 | 0.686296 | 0.422070 | -0.000316 |

La differenza della testa congiunta rispetto all'originale è **−0,000316** (IC95% bootstrap appaiato per sequenza: **[−0,000855, +0,000237]**); su r3 è **−0,001247**. Rispetto al controllo indipendente corretto: **−0,000228** globale, IC95% **[−0,000500, −0,000005]**. Questo intervallo condizionato al protocollo non corregge tutta la storia di esplorazione del progetto. Nessuna modifica è stata promossa in produzione.

## Ipotesi e differenza dai tentativi precedenti

La vecchia opzione `joint=1` era già presente e il log `logs/JT1.log` documenta un GRU128 a uno strato, quattro epoche, 225 classi prezzo×prezzo; quel decoder marginalizzava prima di applicare momenti per-target. Qui il confronto usa un backbone minGRU192 congelato e **supporto sparso specifico del regime**: coppie `(round(y0/unit),round(y1/unit))` stimate soltanto nel fitting. Su r3 sono 21 coppie e tutte le coppie quantizzate osservate nel fitting sono rappresentate. La testa congiunta ha quindi 21 classi effettive contro le 30 marginali del controllo; il padding a 96 classi è mascherato e non aggiunge classi attive.

Per ogni classe congiunta c e target k si stimano i momenti `m1=E[|y_k|y_k|c,r]`, `m0=E[|y_k||c,r]`; la previsione usa `Σ p(c)m1 / (Σ p(c)m0 + 1e-4)`. Si applica uno shrinkage di 20 osservazioni effettive verso il template in tick per rendere stabili le celle rare. Non si decodifica con la media ordinaria E[y]. I logit iniziali derivano dal prodotto delle due marginali del backbone; viene ottimizzato un residuo lineare sulle 192 feature nascoste. Il controllo ottimizza analoghi residui indipendenti, con dati, ottimizzatore, loss, calendario ed esposizione identici.

## Protocollo effettivo

- Backbone: `runs/LE8TM_s700_last.pt`. Il log indica `kd=0`, `look=''`, `vrep=0`: la dicitura nominale `addvalid=v1` non inserisce sequenze valid nel pool quando la ripetizione è zero. È usato il checkpoint finale fissato, non un checkpoint scelto oggi su V2.
- Cache: 512 sequenze train, 160 righe per sequenza; tutte le 1.873 sequenze valid, 160 righe valutate ciascuna. Per train il campionamento segue `.1+train_pm`, con approssimazione dei pesi inversi per un campione senza ripetizione dello 0,8%; per valid i pesi `numero_righe_valutate/160` preservano il peso relativo delle sequenze. Il limite di questo campionamento riguarda fitting e selezione, non il test finale.
- V1 viene divisa prima dell'ottimizzazione in 624 sequenze fitting e 312 selezione; V2 contiene le altre 937. I target V2 non entrano nel fitting, nelle tabelle o nella selezione nuova.
- Due semi delle teste, 701 e 1701; AdamW lr=.001, decay=.1, massimo 20 epoche. Checkpoint fissati a 0/1/2/4/8/12/20 epoche; pesi di miscela fissati a 0/.1/.25/.5/1. La selezione V1 sceglie per entrambe **epoca20, α=.25**. Gli altri regimi mantengono esattamente la previsione originale.
- La scelta è salvata in `matched_r3_selection.json` prima del relativo test esterno. La testa congiunta non ha cambiato parametri durante la correzione del controllo; la verifica a righe complete riutilizza per essa momenti identici, controllando uguaglianza di stato e miscela.
- Il controllo iniziale aveva CE media sui due target mentre la CE congiunta descriveva la probabilità della coppia. La revisione ha corretto il controllo alla **somma** delle CE marginali, quindi ha ripetuto lo stesso calendario e selezione V1, senza aggiungere iperparametri. I risultati autorevoli sono quelli con prefisso `matched_`.

Il restringimento a r3 è stato deciso **prima di leggere i primi risultati V2**, vedendo soltanto la copertura nel fitting: r0 aveva 529 coppie e la cap96 ne copriva il67,5%; r3 ne aveva21 e copertura100%. Il primo screen su tutti i regimi e i risultati precedenti alla correzione CE rimangono salvati per trasparenza, ma non determinano la conclusione qui riportata.

## Portata e risorse

Questo è un test di **readout lineare su un solo backbone congelato**, non una confutazione di ogni architettura congiunta. Due semi delle teste non misurano la variabilità tra backbone. V2 era già stato consultato in ricerche storiche; qui non è stato usato per nuove scelte, ma non si rivendica un holdout mai visto dall'intero progetto. Si riusano encoder Unmix e modello di maschera esistenti; il manifesto registra questa limitazione.

La verifica completa conferma il segno dello screen campionato (−0,000317 stimato, −0,000316 su tutte le righe): il risultato non dipende dal rumore del campionamento delle righe. L'allenamento delle teste è durato pochi secondi; estrazione47,7s, prima verifica completa79,8s con GPU condivisa, controllo corretto34,7s ricalcolando soltanto le346 sequenze r3. Picco allocato durante l'inferenza circa151MB; cartella circa190MB. **Nessun noleggio aggiuntivo, nessuna modifica alla produzione.**

## Artefatti e riproduzione

- `manifest.json`: hash del backbone, script, checkpoint e tabelle; separazione delle partizioni verificata.
- `matched_full_v2_results.json`: risultati autorevoli, metriche per regime e 2.000 bootstrap per confronto.
- `matched_full_v2_moments.npz`: momenti per sequenza per riprodurre i punteggi senza GPU.
- `matched_r3_heads_selected.pt`, `fit_tables.npz`: teste realmente addestrate e decoder stimati nel fitting.
- `experiment.py`: estrazione causale completa delle sequenze, poi selezione delle righe da conservare.
- `train_r3_heads_matched.py`: ottimizzazione e selezione interna.
- `evaluate_full_v2.py` e `evaluate_full_v2_matched.py`: test completo iniziale e riuso verificato dei momenti immutati.

Non consiglio un pacchetto submission per questa variante: il candidato perde contro il backbone e contro il controllo indipendente. Il prossimo investimento va a una rappresentazione diversa nel backbone, con lo stesso protocollo di selezione, non all'allargamento di questa testa.
