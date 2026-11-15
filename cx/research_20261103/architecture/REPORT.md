# Audit di teacher, regime r3 e budget CPU — 3 novembre 2026

L'esperimento economico più utile è correggere il giudice dei nuovi readout prima di allenare un'altra famiglia. I file chiamati `G2*_oof` migliorano il teacher instradato di appena **+0,000034** su tutta la validazione; l'intervallo bootstrap include zero. Il valore **0,72770 OOF del brief non è riprodotto** dagli artefatti presenti. Non è stata affittata alcuna GPU, avviato training o modificato un file di produzione.

## Risultati ricalcolati

Script: [audit_teachers.py](/workspace/cx/research_20261103/architecture/audit_teachers.py). Dati e statistiche: [teacher_audit.json](/workspace/cx/research_20261103/architecture/teacher_audit.json), [teacher_sequence_moments.npz](/workspace/cx/research_20261103/architecture/teacher_sequence_moments.npz).

Metrica: clip di **target e previsione a ±2**, peso `abs(target_clippato)`, sola maschera ufficiale dopo warm-up 99, somma globale dei momenti float64; due correlazioni, poi media. Split identici a `common.splits()`: V1/V2 sono **936/937 sequenze assegnate casualmente**, non le prime/ultime 946 e non due periodi temporali. Fonti: [common.py:28](/workspace/cx/common.py:28), [common.py:36](/workspace/cx/common.py:36).

| Artefatto | Tutta valid | V1 | V2 | r3 su V2 |
|---|---:|---:|---:|---:|
| `valid_tchE8ARTK.orig.npy` | .695165 | .698203 | .692249 | .432162 |
| `valid_tchLTARTK.orig.npy` | .695693 | .698617 | .692876 | .434964 |
| `valid_tchG2A_oof.npy` | .695427 | .698195 | .692767 | .433011 |
| `valid_tchG2B_oof.npy` | .695812 | .698578 | .693147 | .434628 |
| `valid_tchE8ARTK.npy`, attuale produzione | .706602 | .709280 | .704007 | .458755 |
| `valid_tchLTARTK.npy`, attuale produzione | .705169 | .707917 | .702503 | .454555 |

Nell'instradamento A per r0–r2 e B per r3, usando l'identità di regime dei dati:

| Giudice | Originale | G2 nominalmente OOF | Differenza | IC 95% bootstrap appaiato |
|---|---:|---:|---:|---:|
| Tutta valid | .695825 | .695859 | +.000034 | [−.000232, +.000288] |
| V1 | .698725 | .698597 | −.000128 | [−.000467, +.000188] |
| V2 | .693033 | .693222 | +.000189 | [−.000250, +.000579] |
| Solo r3 V2 | .434964 | .434628 | −.000336 | [−.001593, +.000863] |

Sono 2.000 ricampionamenti di **sequenze intere**, con gli stessi indici per originale e candidato. Gli intervalli descrivono l'incertezza campionaria condizionata a questi file; non correggono selezione delle varianti, consultazione ripetuta di V2, dipendenze tra sequenze o genealogie non documentate. Il punteggio di routing qui usa il regime noto, non misura gli errori del classificatore a riga 99.

## Provenienza: difetti provati e limiti ancora aperti

1. **Sovrascrittura di un nome OOF con contenuti di produzione, provata.** [build_tchg2.py:203](/workspace/cx/build_tchg2.py:203) mescola 65% del candidato OOF e 35% di modelli full-valid; alle righe 208–209 salva il risultato nei nomi `valid_tchE8ARTK.npy` e `valid_tchLTARTK.npy`. Questi file attuali non possono fungere da pseudo-target puliti per un esperimento che dichiari V2 esclusa. Le copie `.orig.npy` sono protette soltanto da un controllo di esistenza: non hanno un manifesto completo dei modelli e dei fold. Questo non rende illegittimo allenare il modello finale su tutta valid; rende inappropriato usare valid per stimarne la generalizzazione.

2. **Nuovi readout di produzione addestrati sulle etichette di tutta valid, provato.** [upgrade_sk3_reg.py:77](/workspace/cx/upgrade_sk3_reg.py:77) seleziona tutte le sequenze per A; [upgrade_sk3_reg.py:192](/workspace/cx/upgrade_sk3_reg.py:192) tutte le sequenze r3 per B; le righe 100 e 211 caricano anche i target veri. Passare un teacher chiamato `_oof` non rende OOF lo studente. Perciò un check di RT72/RT73 sulla validazione misura compatibilità/runtime e fitting, non il vantaggio sul test.

3. **Contaminazione del primo esperimento di ricerca, provata dal codice.** [exp_head_research_v2.py:20](/workspace/cx/exp_head_research_v2.py:20) usa `train_tchE8A.npy`; quel teacher deriva da sei LE8A addestrati su train più **tutta valid**, come documentato ed eseguito da [queue_prod1.sh:2](/workspace/cx/queue_prod1.sh:2). Il loss distilla questo teacher con coefficiente 15 ([exp_head_research_v2.py:137](/workspace/cx/exp_head_research_v2.py:137)). Quindi il fatto che i batch dello studente contengano solo Train+V1 non esclude l'informazione di V2.

4. **Il secondo esperimento corregge solo il ramo train.** [exp_combined_head_v2.py:18](/workspace/cx/exp_combined_head_v2.py:18) usa `train_tchE8.npy`, ma alla riga 19 conserva `valid_tchE8ARTK.npy` per i batch V1. Con i file attuali c'è certamente contaminazione dal punto 1. Anche un teacher cross-fitted a due metà richiede attenzione: V1 viene predetta da modelli allenati su V2 ([queue_rt51.sh:18](/workspace/cx/queue_rt51.sh:18), [queue_rt52.sh:19](/workspace/cx/queue_rt52.sh:19)); distillare quei target V1 e poi valutare lo studente su V2 crea un percorso indiretto da V2 al training. Il componente nuovo G2 per V1 usa espressamente modelli Train+V2 ([build_tchg2.py:158](/workspace/cx/build_tchg2.py:158)). La genealogia completa del vecchio `E8ARTK.orig` non è stata ricostruita: non si attribuisce retroattivamente un contenuto a ogni run storico in base al file attuale.

5. **I file `G2*_oof` non sono dimostrati contaminati in ogni predizione.** I nomi dei membri e diversi log sono compatibili con predizioni escluse dal training diretto. Esempio `LE8FTK40_s197`: `addvalid=v1`, `kd=0`; `STE8TK15E_s96`: `addvalid=v1`, `teacher=train_tchE8`, `kd=30`. Ma il builder non verifica l'albero delle dipendenze degli altri membri né l'origine dei file `.orig`; i pesi di miscela sono stati esplorati su V2 in [eval_oof_v2_pool.py:153](/workspace/cx/eval_oof_v2_pool.py:153). È corretto chiamarli **artefatti nominalmente OOF**, non una prova definitiva di generalizzazione. Le tabelle spread di [make_csub6_tkspr.py:155](/workspace/cx/make_csub6_tkspr.py:155) usano target train e non sono una fuga di etichette valid.

La correzione necessaria è un fold esterno: tutti i teacher che generano target per **qualunque riga** del training dello studente devono escludere il fold esterno. Un OOF interno si costruisce solo dentro Train+V1. Pesi delle miscele, epoche e varianti vanno scelti dentro il fold interno; V2 serve una sola volta alla verifica finale. Per dati ordinati temporalmente occorrono metadati temporali affidabili e separazione delle sequenze contigue; l'indice della matrice non dimostra l'ordine temporale.

## r3: cosa merita ancora risorse

Il brief propone molte linee già esaminate. [eda2/f8_cambio_quota/findings.md](/workspace/cx/eda2/f8_cambio_quota/findings.md) documenta che la direzione di `t0-t1` coincide col prossimo cambio quota per il 97,4% del peso di r3. Il modello già raggiunge AUC .999 a 0–5 righe dall'evento; nelle attese 100–500 l'AUC è .587 e le code sono entrambe grandi. Il correttore LightGBM con 27 feature causali di svuotamento, velocità, trade e attività i1 aggiunge solo +.00077/+ .00010 tra le due metà. Un precedente correttore con 367 feature peggiorava il metrico (−.005 r3; [LIBRO_NERO.md:176](/workspace/cx/LIBRO_NERO.md:176)). Non è supportato prevedere un salto .41→.45 da Hawkes/VPIN/queue-depletion aggiunti genericamente.

I guadagni TCN/LRU sulle quiete lunghe sono documentati, ma spesso concentrati in c1 e già inclusi nei teacher. GLA non ha aggiunto nulla una volta presenti TCN/LRU ([LIBRO_NERO.md:196](/workspace/cx/LIBRO_NERO.md:196)); lo stesso vale per Transformer piccoli (riga 211), S6/Mamba (riga 76), event-clock e alberi (righe 233–237). Larghezza/profondità maggiori sono già risultate nulle o negative (righe 60 e 102). Queste sono evidenze storiche, non esperimenti rieseguiti oggi.

**Priorità pratica:** ripetere il confronto del readout SK3/REG con teacher esterni a V2 e baseline a pari recipe; misurare globale, r3, c0/c1/c2 e quiete >200 righe. Il guadagno marginale del G2 r3 è oggi negativo nella stima puntuale, quindi non c'è evidenza per investire in altri studenti G2 prima di questo controllo.

**Un candidato ancora distinto, ma speculativo:** una piccola Gated DeltaNet causale come membro del teacher, non come studente CPU. La GLA locale ([common.py:383](/workspace/cx/common.py:383)) usa cancellazione e aggiornamento additivo; Gated DeltaNet aggiunge una correzione selettiva della memoria con delta rule. Questo è un meccanismo diverso dalla GLA già chiusa; la letteratura dimostra vantaggi in benchmark di sequenze e linguaggio, non in questo LOB. Fonti primarie: [paper ICLR 2025](https://arxiv.org/abs/2412.06464), [implementazione ufficiale NVIDIA](https://github.com/NVlabs/GatedDeltaNet).

Prima di un training completo: test di parità tra streaming/chunk e reset di sequenza, preflight di memoria e throughput sulla GPU già disponibile; poi stesso front-end/target/perdita del controllo, almeno 3–4 semi, selezione del peso teacher nel fold interno. Il criterio è il guadagno incrementale **sul teacher completo**, non il solo score del membro o la sua bassa correlazione. Non ci sono evidenze per promettere +.005 né un costo compatibile con un determinato budget complessivo senza prima misurarne il tempo; il tetto autorizzato è €0,50/ora.

Un teacher bidirezionale o look-ahead è un esperimento a informazione privilegiata: può generare target di training, ma il suo score non è confrontabile col teacher causale. La decisione va presa sullo studente causale completamente escluso dal fold esterno. Il progetto ha già testato Rao–Blackwell/look-ahead: i miglioramenti locali non hanno sempre passato la distillazione o il test sul sito ([LIBRO_NERO.md:30](/workspace/cx/LIBRO_NERO.md:30)).

## CPU: sei modelli nei pesi non significano sei modelli per riga

Dopo warm-up il pacchetto chiama A **oppure** B ([make_csub6_tkspr.py:142](/workspace/cx/make_csub6_tkspr.py:142)); ciascun lato contiene tre modelli. Il kernel itera sui modelli del lato attivo ([cmg/mgu16x.c:176](/workspace/cx/cmg/mgu16x.c:176)). Un quarto modello aumenta il lavoro di quel lato di circa un terzo, non di un sesto del lavoro totale. Con le proporzioni reali valid A=1176/1873 e B=697/1873, un'approssimazione a pari costo per modello è +20,9% per A4 e +12,4% per B4; il vero costo dipende anche dal readout SK3 e dallo sharing del front-end. Sono stime, non benchmark di pacchetti a sette modelli.

Il coordinatore ha misurato, su 8 sequenze float32 intere, due passaggi e un core fissato: RT52 **55,80 μs/riga**, RT72 **62,87 μs/riga** (ultima esecuzione, con hash del kernel e controllo di integrità degli input). Sono controlli locali, non certificazione dei 60 minuti sul server; vedere [contract_results.json](/workspace/cx/research_20261103/contract_results.json). Il registro documenta un timeout a 61m57 quando una stima locale era 35 minuti, e variabilità del sito ([LIBRO_NERO.md:147](/workspace/cx/LIBRO_NERO.md:147)). Non assumere dieci minuti utilizzabili. Tra A4/B4, B4 è il candidato meno costoso per la distribuzione valid, ma senza guadagno fuori campione dimostrato non c'è motivo di consumare margine runtime.

## Riproduzione

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /venv/main/bin/python /workspace/cx/research_20261103/architecture/audit_teachers.py
```

Il programma legge gli array memmap una sequenza alla volta, salva soltanto ~1 MB di momenti e JSON nella cartella di ricerca, e registra hash SHA-256 del codice e dei teacher, oltre a timestamp/dimensioni. Non importa moduli GPU e non cambia i dati sorgente. I teacher restano file mutabili: per riprodurre esattamente questi numeri in futuro servirà conservarne i byte prima di qualunque rigenerazione; gli hash del rapporto identificano la versione esaminata.
