# Il test più quieto premia la robustezza

Le mosse con più probabilità di alzare il punteggio sul test nascosto non aggiungono modelli: correggono come il modello si comporta nei lunghi tratti senza movimenti di prezzo (le «quiete») e quale architettura legge il libro ordini. In ordine di priorità: una prova di sforzo numerica del programma di inferenza (il «kernel» in C che calcola le previsioni sul sito) nelle quiete lunghe; la nuova cella di memoria RG-LRU montata dietro il front-end collaudato (la parte che traduce le 112 colonne grezze in prezzi e code) sul regime a tick più piccolo (il «tick» è il passo minimo di prezzo; i «regimi» sono i quattro tipi di strumento della gara); un meccanismo esplicito che tenga ferma la memoria del modello quando l'ingresso non cambia. La letteratura conferma lo schema già visto sul sito: quando il test viene da un periodo diverso passano i miglioramenti di rappresentazione, di architettura e di correttezza numerica; non passano gli ensemble (medie di più modelli) più grandi, i metodi che forzano il modello a comportarsi allo stesso modo in periodi diversi e i guadagni misurati nello stesso periodo dell'addestramento. La leva più grande delle gare simili, cioè aggiornare il modello con i valori veri che arrivano durante il test (da +0,006 a +0,008 in Jane Street 2024), qui è **vietata dal regolamento** ([Grigoreva, 8° posto](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md); [ricostruzione del 2° posto](https://github.com/cweill/jane-street-causal-forecasting)); la versione lecita, dentro una sola sequenza (un blocco indipendente di 20.000 righe), la squadra l'ha già misurata nulla. Stima onesta: le idee trovate valgono insieme da +0,001 a +0,003, cioè 0,671–0,673; l'obiettivo 0,676 richiede un'altra scoperta della taglia del difetto del kernel (+0,0026), che non si può programmare. La gara chiude il 15 novembre ([pagina ufficiale](https://wundernn.io/connectome)): le prime tre mosse costano ore o un giorno, le altre no.

## Sul sito passa ciò che cambia architettura, ingressi e numerica

Tre gruppi di fonti indipendenti ripetono quello che la squadra ha visto sul sito.

Il primo sono i grandi confronti sul «cambio di periodo» (si addestra su un periodo, si prova su uno successivo). In Wild-Time, su 13 metodi a confronto, **nessuno è più robusto in modo coerente dell'addestramento normale** ([Wild-Time](https://ar5iv.labs.arxiv.org/html/2211.14238)). In DomainBed nessun algoritmo lo supera di più di circa un punto ([DomainBed](https://ar5iv.labs.arxiv.org/html/2007.01434)). Sui dati industriali di TabReD le ricette di addestramento più elaborate «per lo più non si trasferiscono» ([TabReD](https://arxiv.org/html/2406.19380v4)).

Il secondo è la gara più simile che abbia pubblicato una prova a distanza di tempo. Nella soluzione ottava classificata di Jane Street 2024, con 200 giorni di distacco tra addestramento e prova, **cambiare architettura porta da 0,0147 a 0,0161**, i bersagli ausiliari (compiti in più dati al modello durante l'addestramento) da 0,0136 a 0,0147, mentre triplicare i semi (lo stesso modello riaddestrato con un avvio casuale diverso) sposta l'insieme da 0,0163 a 0,0162 ([Grigoreva](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md)).

Il terzo sono le gare Wunder stesse. Nei resoconti pubblici dei partecipanti le reti più grandi non aiutano (384 unità contro 192: +0,003, non significativo) e i modelli senza «cancelli» (le manopole interne che decidono quanto ricordare) perdono da 0,007 a 0,052 ([dozken](https://github.com/dozken/wunder/tree/main/challenge-3); [jy447](https://jy447.github.io/)).

Le quiete, poi, sono povere di informazione per chiunque. Il segnale del libro decade in pochi scambi: per un titolo liquido, la somiglianza tra lo sbilanciamento delle code (le quantità in attesa a ogni livello di prezzo) di adesso e quello futuro scende a 0,49 dopo 7 scambi e a 0,03 dopo 100 ([Lehalle e Neuman](https://arxiv.org/abs/1704.00847)). Circa l'**80% della prevedibilità ottenibile viene dagli ultimi 10 millisecondi o 10 scambi** ([Aït-Sahalia e altri](https://www.nber.org/papers/w30366)). È lo stesso limite che la squadra ha misurato sulle attese lunghe del tick grande (lo strumento in cui il prezzo si muove di rado e di un passo alla volta). Conseguenza: un test più quieto abbassa il punteggio di tutti e non apre un segnale nuovo. Nelle quiete si guadagna soprattutto non sbagliando.

Nessuno studio trovato prova il caso «test più quieto dell'addestramento». Su questo punto la squadra ha più dati della letteratura.

Per separare i fatti dalle congetture uso tre etichette. **Solido**: letto nella fonte originale, oppure misurato dalla squadra sul sito. **Indizio**: resoconto di un singolo partecipante, riassunto di terzi o solo abstract (il riassunto iniziale di un articolo). **Ipotesi**: ragionamento delle note di ricerca, mai verificato da nessuno.

## Nove mosse in ordine: le prime tre costano al più un giorno

La tabella mette insieme le idee esterne e le otto idee della squadra. I guadagni sono stime mie di ordine di grandezza, non misure.

| N. | Mossa | Guadagno plausibile sul sito | Costo | Rischio | Solidità |
|---|---|---|---|---|---|
| 1 | Prova di sforzo numerica nelle quiete lunghe | da 0 a +0,002 | mezza giornata, nessun addestramento | quasi nullo | meccanismo solido, guadagno ignoto |
| 2 | Cella RG-LRU dietro il front-end standard sul tick più piccolo (idea 1) | da +0,0005 a +0,001 | 1 giorno | medio (tempo di calcolo, numerica) | indizio forte |
| 3 | Giudice a due direzioni e scelta finale per stabilità (idea 2) | 0 diretto; evita invii sbagliati | basso | basso | solido |
| 4 | Memoria ferma nelle quiete (idea 7) | da 0 a +0,001 | misura: ore; variante: 1–2 giorni | medio | meccanismo solido, beneficio ipotesi |
| 5 | Testa «corsa o tocco» sul tick grande (idea 3) | da 0 a +0,002, poco probabile | tabella: 1 ora; catena: 3+ giorni | alto | struttura solida, tetto basso |
| 6 | Bersagli a più orizzonti, sui maestri (idea 8) | fino a +0,0005 | 2–3 giorni | basso | indizio |
| 7 | Fine-tuning ammorbidito, una sola sonda (idea 6) | da −0,0005 a +0,0005 | ore | medio | prove discordi |
| 8 | Lead-lag non centrato nel nuovo front-end (idea 5) | come la 2, in alternativa | 2+ giorni | medio | direzione solida |
| 9 | Risparmio di calcolo come assicurazione (idea 4) | 0 | 1–2 giorni | medio | risparmio: indizio; uso: contraddetto |

### 1. Prova di sforzo numerica nelle quiete lunghe

**Cosa fare.** Prima di ogni nuovo addestramento, far girare ogni studente del pacchetto record (lo «studente» è il modello piccolo e veloce che imita un grande insieme, il «maestro») sia nel kernel C sia nel codice di addestramento, su sequenze intere da 20.000 righe in cui il libro viene «congelato» ad arte per 2.000–10.000 righe. Confrontare riga per riga. Guardare tre cose: lo scarto massimo nel tempo, quanti valori interi a 8 bit (int8) toccano il limite dentro le quiete, e se l'ampiezza delle previsioni cresce durante il congelamento. Includere i vecchi studenti minGRU (la cella di memoria precedente).

**Perché.** È l'unica classe di modifica che sul sito ha reso tre volte più che in locale. Il meccanismo è documentato: in PyTorch, con la precisione mista (calcoli in parte a 16 e in parte a 32 bit, per andare più veloci), alcune funzioni come sigmoide, tangente iperbolica e radice quadrata restano nel formato a 16 bit dell'ingresso, mentre esponenziale, softplus e potenza passano a 32 bit ([documentazione PyTorch](https://docs.pytorch.org/docs/2.15/amp.html)). Ogni operazione del primo gruppo è un possibile scarto tra addestramento e kernel. Le implementazioni di riferimento tengono la ricorrenza a 32 bit ([Mamba](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py); [RecurrentGemma](https://github.com/google-deepmind/recurrentgemma/blob/main/recurrentgemma/torch/layers.py)). Nelle reti ricorrenti a numeri interi l'errore di arrotondamento si accumula lungo gli strati e lungo il tempo ([Li e Alvarez](https://arxiv.org/abs/2101.05453)). Anche una funzione approssimata nel kernel fa parte del modello: quella di LPCNet restituisce esattamente 0 o 1 per ingressi grandi ([Valin e altri](https://arxiv.org/abs/2202.11169)).

**Perché regge al cambio di periodo.** Non è una scommessa statistica. È correttezza nella zona che il test pesa di più. I confronti su finestre corte non possono rivelare una perdita con costante di tempo di migliaia di righe (ipotesi delle note, coerente con il difetto già trovato).

**Costo e rischio.** Mezza giornata, nessun addestramento. Può non trovare nulla.

### 2. Cella RG-LRU dietro il front-end standard sul tick più piccolo (idea 1)

**Cosa fare.** Completare l'esperimento in corso. Se i membri guadagnano sul tick più piccolo con semi appaiati, anche nelle celle di quiete, scrivere il kernel. Calcolare il decadimento della memoria in scala logaritmica e a 32 bit, in modo identico in addestramento e in C, come fa RecurrentGemma ([codice](https://github.com/google-deepmind/recurrentgemma/blob/main/recurrentgemma/torch/layers.py)).

**Perché.** La RG-LRU ha un cancello fatto per «scartare l'ingresso e conservare tutta la storia» quando l'ingresso non dice nulla ([Griffin](https://arxiv.org/abs/2402.19427)). Gli studi che smontano queste celle pezzo per pezzo mostrano che il modo di scrivere il decadimento e la normalizzazione contano ciascuno ([LRU](https://ar5iv.labs.arxiv.org/html/2303.06349)), e che attorno a una cella minima della stessa famiglia i pezzi di contorno (una piccola convoluzione e uno strato denso) portano il risultato da 0,46 a 0,59 su un compito di prova ([minGRU](https://arxiv.org/abs/2410.01201)). **Limite**: nessun confronto pubblicato tra le due celle a larghezza 200 su serie rumorose. L'indizio più forte è interno (registro della squadra): a parità di front-end la cella vale circa +0,003 sul tick più piccolo, cioè circa +0,001 globale.

**Perché regge.** È la classe di modifica che ha già passato il sito e la prova a distanza di Jane Street.

**Costo e rischio.** Un giorno tra kernel, parità (uscite uguali tra kernel e codice di addestramento) e tempi. Il costo di calcolo sta nello strato denso, non nella ricorrenza (conto delle note): se il tempo stringe si riduce quello. Attenzione: una cella addestrata a 32 bit perde il «blocco esatto» che l'arrotondamento a 16 bit regalava per caso (ipotesi delle note); va controllata nelle quiete (vedi mossa 4).

### 3. Giudice a due direzioni e scelta finale per stabilità (idea 2)

**Cosa fare.** Accettare una modifica solo se aiuta in entrambe le direzioni (addestrare sul primo periodo e provare sul secondo, e viceversa) e se non perde in nessuna cella «regime × durata della quiete». Aggiungere la prova della distanza: un guadagno che si restringe quando cresce il distacco temporale è adattamento al periodo e va scartato (ipotesi delle note). Per la scelta finale, tra candidati entro ±0,0005 (il rumore del sito stimato dalla squadra) prendere il più semplice e veloce.

**Perché.** Una validazione più vicina all'addestramento di quanto lo sia il test è ottimista in modo sistematico. Validare nella direzione temporale opposta, a distanza pari a quella del test, rende +2,18% rispetto alla divisione abituale, con instabilità molto minore di una divisione casuale ([Cai e Ye](https://arxiv.org/html/2502.20260v2)). Esistono casi reali in cui il punteggio nello stesso periodo e quello fuori periodo vanno in direzioni opposte ([Teney e altri](https://arxiv.org/abs/2209.00613)). Il vincitore di Ubiquant ha escluso modelli che miglioravano la classifica pubblica ma erano instabili in validazione ([1° posto Ubiquant](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy)).

**Limiti.** La prova che questo giudice segua un terzo periodo è indiretta (dati tabellari). Per il tick grande la squadra non ha mai avuto un giudice locale affidabile. Va usato come filtro, non come oracolo.

**Sul tempo.** Un partecipante ha visto lo stesso modello passare da 38m19s a 64m04s sulla piattaforma in giorni diversi ([dozken](https://raw.githubusercontent.com/dozken/wunder/main/challenge-3/RESUME.md)). La classifica finale nasce da una nuova esecuzione sui dati privati ([regole](https://raw.githubusercontent.com/dozken/wunder/main/challenge-3/wunder_docs/04_rules.md)). Il margine di tempo non va speso.

### 4. Memoria ferma nelle quiete (idea 7)

**Cosa fare.** Prima misurare, a costo zero: l'ampiezza della memoria interna degli studenti RG-LRU in funzione delle righe passate dall'ultimo cambio di quotazione. Se cresce, tre rimedi, dal più semplice: un blocco esplicito (sotto una soglia il cancello vale esattamente 1 e l'ingresso pesa 0), identico in addestramento e in C; un tetto morbido sui cancelli, come in xLSTM 7B ([xLSTM 7B](https://arxiv.org/abs/2503.13427)); l'aggiornamento «convesso» della minGRU (una media pesata tra memoria vecchia e valore nuovo) per i soli canali a memoria lunga. Inoltre, se gli studenti sono addestrati su spezzoni che partono da memoria azzerata, passare la memoria da uno spezzone al successivo.

**Perché.** La normalizzazione usata dalla RG-LRU compensa la crescita della memoria solo se gli ingressi non sono correlati nel tempo; con ingressi correlati la memoria cresce comunque ([Zucchet e Orvieto](https://arxiv.org/abs/2405.21064)). Con ingresso costante il fattore di amplificazione è circa 14 per un canale che dimentica l'1% a riga e circa 45 per uno che dimentica lo 0,1% (conto delle note, verificabile in due righe, non pubblicato). I modelli ricorrenti sbagliano quando in prova arrivano a stati mai visitati in addestramento; passare la memoria tra spezzoni è il rimedio meglio documentato: circa 500 passi di addestramento aggiuntivo hanno portato modelli addestrati su 2.000 elementi a funzionare su 128.000 ([Buitrago Ruiz e Gu](https://arxiv.org/abs/2507.02782)). Nel parlato lo stesso rimedio ha ridotto l'errore da 49,0 a 16,2 ([Narayanan e altri](https://arxiv.org/abs/1910.11455)).

**Contro.** Griffin estrapola ad almeno 4 volte la lunghezza di addestramento senza interventi ([Griffin](https://arxiv.org/abs/2402.19427)). Sui vecchi studenti la squadra non ha trovato alcun degrado della memoria lungo la sequenza (registro della squadra): la verifica riguarda le celle nuove. Nessuna fonte misura la deriva di queste celle sotto ingresso costante per 10.000 righe: il beneficio è un'ipotesi.

**Costo e rischio.** La misura costa ore. Le varianti richiedono di riaddestrare gli studenti: 1–2 giorni.

### 5. Testa «corsa o tocco» sul tick grande (idea 3)

Un «tocco» è un movimento di un tick che rientra; una «corsa» prosegue per più tick. La «testa» è l'ultimo strato del modello, quello che produce la previsione.

Il tick grande porta circa il 47,7% del peso della metrica ed è il regime previsto peggio (0,44 contro 0,70–0,72 degli altri) ([jy447](https://jy447.github.io/)); secondo la misura della squadra, il 42% di quel peso sta sulle righe di corsa.

**Cosa fare.** Prima una tabella di un'ora sui libri decodificati: frequenza di corsa in funzione di cinque grandezze. Sono: la coda al livello successivo nella direzione del movimento; la coda opposta; se il livello è stato svuotato da scambi o da cancellazioni; la dimensione degli ultimi scambi aggressivi (ordini eseguiti subito contro il libro); la frequenza di corse vista fin lì nella stessa sequenza. Solo se la tabella separa, costruire una testa ausiliaria «a catena» nei membri del maestro: probabilità di un livello in più, dato che si è arrivati al livello k.

**Perché.** Arrivati a un livello, la probabilità di andare oltre «dipende fortemente dalla quantità a quel livello»; una rete costruita così batte quella normale sul 94–97% di 489 titoli, con guadagni medi piccoli (0,6% e 3,5% di errore in meno) ma più grandi sui movimenti di più livelli ([Sirignano](https://arxiv.org/abs/1601.01987)). La frequenza di base delle corse dipende da un solo parametro, legato alla volatilità per scambio, ed è bassa sui tick grandi ([Dayri e Rosenbaum](https://arxiv.org/abs/1207.6325)). Nel modello classico a un solo livello, conoscere quasi con certezza la direzione del primo movimento non dice nulla sulla corsa oltre la frequenza di base (deduzione delle note dalla formula di [Cont e de Larrard](https://arxiv.org/abs/1104.4596)): è esattamente il sintomo della squadra. Un «salto di prezzo» al prossimo scambio si prevede con AUC attorno a 0,80 (una misura di separazione: 0,5 è il caso, 1 è perfetto) usando volume al miglior livello, segno dell'ultimo scambio e dimensione dell'ultimo ordine aggressivo ([Zheng e altri](https://arxiv.org/abs/1204.1381)).

**Il tetto.** Il modello di riferimento per i tick grandi riproduce la realtà solo se circa l'85% dei cambi di prezzo è accompagnato da un rimescolamento del libro venuto da fuori (numero letto in automatico, da ricontrollare) ([Huang, Lehalle e Rosenbaum](https://arxiv.org/abs/1312.0563)). Le corse, cioè, in gran parte non stanno nel libro prima del movimento. Una fonte dissente e attribuisce più peso alle dimensioni degli ordini, a livello di abstract ([Bodor e Carlier](https://arxiv.org/abs/2405.18594)).

**Perché regge.** La frequenza di base cambia con il regime di mercato; stimarla dentro la sequenza (lecito) permette al modello di adattarsi invece di portarsi dietro quella del periodo di addestramento (ipotesi).

**Costo e rischio.** La catena completa richiede più di tre giorni, quindi probabilmente oltre la chiusura. Rischio alto: nessun giudice locale, e i guadagni locali sul tick grande finora non sono arrivati al sito.

### 6. Bersagli a più orizzonti, ma sui maestri (idea 8)

**Cosa fare.** Aggiungere ai membri del maestro uscite che prevedono lo stesso movimento su orizzonti più lunghi, misurati in numero di cambi di prezzo e non in righe.

**Perché.** In Jane Street due bersagli a orizzonte più lungo hanno reso circa +0,001 e hanno retto alla prova a distanza ([Grigoreva](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md)). Sui libri ordini l'addestramento a più orizzonti alza la quota di casi nel gruppo dei modelli migliori dal 63–74% al 78–84% ([Lucchese e altri](https://arxiv.org/abs/2211.13777)). L'orizzonte utile è circa due cambi di prezzo medi ([Kolm e altri](https://econpapers.repec.org/RePEc:bla:mathfi:v:33:y:2023:i:4:p:1044-1081)).

**Limiti.** La squadra usa già la forma più forte (etichette che guardano avanti). Negli studenti domina l'imitazione del maestro, quindi un compito in più messo lì conta poco; e del guadagno ottenuto sui maestri arriva agli studenti circa un terzo (registro della squadra). Due prove vicine, cioè un pre-addestramento a prevedere il futuro delle colonne e teste ausiliarie sugli studenti, erano già risultate nulle (registro della squadra). Guadagno atteso piccolo, 2–3 giorni di catena.

### 7. Fine-tuning ammorbidito: una sola sonda (idea 6)

Il «fine-tuning» è il breve riaddestramento finale sul periodo recente.

**Cosa fare.** Non toglierlo. Se avanza un invio: un pacchetto con i pesi mescolati tra prima e dopo il fine-tuning (metodo WiSE-FT; per esempio 70% dopo e 30% prima). Costo di inferenza zero; vanno ricalcolati gli intervalli int8 e i riferimenti dell'autotest.

**A favore.** Su dati diversi da quelli di addestramento («fuori distribuzione») il fine-tuning completo rende circa il 7% in meno rispetto a riaddestrare il solo ultimo strato ([Kumar e altri](https://arxiv.org/abs/2202.10054)). L'interpolazione dei pesi recupera 4–6 punti sotto spostamento ([WiSE-FT](https://arxiv.org/abs/2109.01903)). Tutto su grandi modelli di visione.

**Contro.** Includere i dati più recenti è il guadagno singolo più grande nello studio sui tabellari (+1,62%) ([Cai e Ye](https://arxiv.org/html/2502.20260v2)). In questa stessa gara un partecipante attribuisce +0,0071 sul sito al fine-tuning sul periodo recente, e dimezzare quei dati gli costa 0,0018 ([jy447](https://jy447.github.io/)). La media dei pesi lungo l'addestramento sul cambio di periodo vince su un insieme di dati e perde su tre ([Wild-Time](https://ar5iv.labs.arxiv.org/html/2211.14238)); la squadra l'ha già misurata nulla. La squadra ha anche già provato l'interpolazione in locale e vinceva sempre il modello rifinito; ma il giudice era dello stesso periodo del fine-tuning, che per costruzione preferisce il «tutto dopo» (registro della squadra; osservazione delle note).

**Lettura.** Il periodo recente è il più vicino al test. Le prove contraddicono «togliere» e sono deboli su «ammorbidire». L'unico giudice è il sito.

### 8. Lead-lag non centrato nel nuovo front-end (idea 5): riserva della mossa 2

Il «lead-lag» è il fatto che uno strumento si muove prima e l'altro lo segue.

**Cosa fare.** Solo se la mossa 2 fallisce. Dare al nuovo front-end lo «spostamento non ancora assorbito»: movimento del primo strumento dall'ultimo cambio di quotazione del secondo, meno il movimento del secondo nello stesso tratto. Tenerlo senza decadimento finché il secondo non si muove. Farlo scattare solo sui movimenti significativi.

**Perché.** Il lead-lag è un fatto stabile; la correlazione raddoppia se si guardano solo i movimenti grandi di chi guida (da 0,5 a 3 tick), e la direzione del prossimo movimento di chi segue si indovina nel 60–64% dei casi contro il 57–59% della sua sola storia ([Huth e Abergel](https://arxiv.org/abs/1111.7103)). Normalizzare gli ingressi «non ha migliorato i risultati» su mille titoli: la rete impara da sé la normalizzazione ([Sirignano e Cont](https://arxiv.org/abs/1803.06917)). Togliere il livello con una centratura cancella segnale.

**Limiti.** Nessuno studio misura quanto dura il segnale attraverso una pausa lunga di chi segue. L'unica prova è la misura della squadra (0,80 contro 0,64). Sul vecchio front-end le caratteristiche lead-lag esplicite erano già risultate inutili (registro della squadra): la rete le ricostruisce da sé, purché il front-end non le cancelli. Quindi conta più smettere di centrare che aggiungere colonne. **Nota sulle regole**: lo studio ristima i coefficienti su 20 giorni mobili, cioè porta informazione tra sequenze: qui vanno usati coefficienti fissi, stimati sull'addestramento.

### 9. Risparmio di calcolo: assicurazione, non leva (idea 4)

**Cosa fare.** Solo se serve tempo per la mossa 2. Usare l'aggiornamento incrementale esatto in numeri interi (si ricalcola solo ciò che dipende dalle colonne cambiate), senza soglie. Prima contare quante righe hanno davvero l'ingresso fermo: il secondo strumento e i timer cambiano anche quando il primo è quieto.

**Perché sì.** Le reti «delta», che propagano solo i cambiamenti, riportano 5,7 e 9 volte meno operazioni su due compiti di parlato e circa 100 su ingressi lenti, ma con un addestramento apposito (letto solo in riassunto) ([Neil e altri](https://arxiv.org/abs/1612.05571)). L'avanzamento in forma chiusa della ricorrenza è esatto solo per il primo strato e non compare in nessuna pubblicazione (ipotesi).

**Perché non come leva.** Il tempo risparmiato comprerebbe modelli in più o più grandi, cioè ciò che non passa. E le approssimazioni morderebbero proprio nelle quiete.

## Le otto idee della squadra: nessuna bocciata, due da ridimensionare

| Idea | Le prove raccolte | Cosa suggerisce di fare diversamente la letteratura |
|---|---|---|
| 1. RG-LRU dietro il front-end standard | **Sostengono**, in modo indiretto: studi sui componenti di [LRU](https://ar5iv.labs.arxiv.org/html/2303.06349) e [minGRU](https://arxiv.org/abs/2410.01201); nessun confronto diretto | Decadimento in scala logaritmica a 32 bit; tagliare lo strato denso se manca tempo; controllare le quiete |
| 2. Giudizio nelle due direzioni e per celle di quiete | **Sostengono** ([Cai e Ye](https://arxiv.org/html/2502.20260v2); [Teney](https://arxiv.org/abs/2209.00613)) | Usarlo come filtro; aggiungere la prova della distanza; mai guardare solo il numero complessivo |
| 3. Testa «corsa o tocco» | **Sostengono la struttura**, avvertono che il tetto è basso ([Sirignano](https://arxiv.org/abs/1601.01987); [Huang e altri](https://arxiv.org/abs/1312.0563)) | Prima la tabella diagnostica; catena livello per livello con grandezze locali; frequenza di corse stimata nella sequenza; lavorare sui maestri |
| 4. Saltare il calcolo a ingresso fermo | **Sostengono il risparmio, contraddicono l'uso** del tempo per più modelli ([Neil](https://arxiv.org/abs/1612.05571); [Grigoreva](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md)) | Solo aggiornamento intero esatto; tenerlo come assicurazione sul tempo |
| 5. Lead-lag che sopravvive alle pause | **Sostengono la direzione, tacciono sulla durata** nelle pause ([Huth e Abergel](https://arxiv.org/abs/1111.7103)) | Spostamento non assorbito, senza decadimento, solo su movimenti grandi; coefficienti fissi |
| 6. Meno adattamento al periodo recente | **Contraddicono «togliere»**; discordi su «ammorbidire» ([jy447](https://jy447.github.io/); [Kumar](https://arxiv.org/abs/2202.10054)) | Tenere il passo; meglio mescolare i dati recenti nell'addestramento da zero che rifinire a parte; una sola sonda sul sito |
| 7. Aggiornamento convesso o guadagno limitato | **Sostengono il meccanismo, tacciono sul beneficio** ([Zucchet e Orvieto](https://arxiv.org/abs/2405.21064)) | Misurare prima la deriva; preferire un blocco esplicito e identico nel kernel; passare la memoria tra spezzoni |
| 8. Bersagli a più orizzonti | **Sostengono**, effetto piccolo ([Lucchese](https://arxiv.org/abs/2211.13777); [Grigoreva](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md)) | Metterli nei maestri, non negli studenti; orizzonti in cambi di prezzo |

## Cose da non fare: più modelli, invarianze, adattamenti al test

| Approccio | Perché no | Fonti |
|---|---|---|
| Più semi, più membri, reti più grandi | Con distacco temporale tre semi in più valgono zero; una squadra con 8 modelli è scesa dal 12° al 29° posto. Un solo studio dice che gli ensemble si trasferiscono, ma la squadra ha misurato di no | [Grigoreva](https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md); [riassunto Jane Street](https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm); [TabReD](https://arxiv.org/html/2406.19380v4) |
| Penalità di invarianza (IRM, V-REx, CORAL, DANN: metodi che obbligano il modello a comportarsi allo stesso modo in periodi diversi) | Non battono l'addestramento normale; IRM può fare peggio; con due soli periodi il segnale di V-REx svanisce | [Wild-Time](https://ar5iv.labs.arxiv.org/html/2211.14238); [Kamath e altri](https://arxiv.org/abs/2101.01134); [Pareto IRM](https://arxiv.org/abs/2206.07766) |
| Adattare tutta la rete durante il test | Peggiora: l'errore passa da 0,786 a 1,320. Una verifica senza fughe di informazione trova guadagni di 0,5% al massimo su quattro insiemi di dati su cinque (articolo di un mese, non ancora rivisto, letto solo nell'abstract) | [TAFAS](https://arxiv.org/html/2501.04970v1); [Fentazi e altri](https://arxiv.org/abs/2610.12232) |
| Ricentrare o riscalare le previsioni per sequenza | Ricentrare: da 0,6823 a 0,5756. Scala ×1,5: −0,0038; ×2: −0,0176 | [dozken](https://github.com/dozken/wunder/tree/main/challenge-3) |
| Correlazione calcolata per spezzone come funzione di perdita | Peggiora con l'addestramento (da 0,5747 a 0,5527) | [dozken](https://github.com/dozken/wunder/tree/main/challenge-3) |
| Celle «a tempo continuo» | Risultato nullo su 11 insiemi di dati rispetto a una cella normale che riceve il tempo trascorso come ingresso | [Mozer e altri](https://arxiv.org/abs/1710.04110) |
| Transformer (un'altra famiglia di reti) e nuove architetture per libri ordini | Su dati nuovi «tutti i modelli calano in modo significativo»; uno studente transformer pareggia a 2,5 volte il costo | [LOBCAST](https://arxiv.org/abs/2308.01915); [jy447](https://jy447.github.io/) |
| Far imitare allo studente gli strati interni del maestro | Abbassa l'accuratezza da 81,1 a 72–76 | [ShiftKD](https://arxiv.org/abs/2312.16242) |

L'adattamento dentro una sola sequenza resta lecito. La sola forma che la letteratura considera sicura è una correzione a pochi parametri sull'uscita di un modello lasciato fermo ([ELF](https://arxiv.org/abs/2502.12920)); la squadra ha però già misurato che dentro una sequenza non c'è nulla di stabile a cui adattarsi, quindi anche questa è da lasciare.

Alcune tecniche forti nelle gare simili violano il regolamento, che vieta dati esterni e impone di azzerare la memoria a ogni nuova sequenza ([FAQ ufficiali](https://raw.githubusercontent.com/dozken/wunder/main/challenge-3/wunder_docs/07_faq.md)).

**[VIETATO]** Aggiornare i pesi con i valori veri di sequenze di test precedenti, come le soluzioni di vertice documentate di Jane Street e il vincitore di Optiver 2023 ([hyd](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution)): porta informazione tra sequenze.

**[VIETATO]** Caratteristiche calcolate su campioni «vicini», anche futuri, come nel primo posto di Optiver 2021 ([nyanp](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970)).

**[VIETATO]** Normalizzare con le statistiche dei giorni precedenti, come DeepLOB ([Zhang e altri](https://arxiv.org/abs/1808.03668)). È lecita solo una statistica corrente che riparte a ogni sequenza.

**[VIETATO]** Pesare l'addestramento verso il test usando gli ingressi del test, o qualunque metodo che richieda dati di test non etichettati ([WILDS 2.0](https://arxiv.org/abs/2112.05090)): è fuga di informazione dal test.

**[VIETATO]** Modelli pre-addestrati su dati di mercato esterni, come [LOBERT](https://arxiv.org/abs/2511.12563) o [TradeFM](https://arxiv.org/abs/2602.23784).

## 0,676 è improbabile; 0,672 è alla portata

Mancano 0,0058. I tre guadagni confermati dal sito finora valgono +0,0008, +0,0005 e +0,0026, e il più grande era la correzione di un difetto.

Le mosse 1, 2 e 4 insieme valgono realisticamente da +0,001 a +0,003. Le mosse sul tick grande hanno il serbatoio più ricco, ma la storia dice che lì i guadagni locali non arrivano al sito e la letteratura dice che le corse sono in buona parte imprevedibili. Stima mia: **0,676 entro la chiusura ha una probabilità attorno al 10%**; 0,671–0,673 è lo scenario realistico.

Due fatti rafforzano questa lettura. Nelle gare simili l'unica leva da +0,006 era l'aggiornamento con le etichette del test, vietato qui. E i resoconti pubblici di questa gara stanno sotto la squadra (0,6645 a fine ottobre) e, secondo il confronto fatto nelle note, non contengono tecniche di peso non ancora provate ([jy447](https://jy447.github.io/)).

Il rischio maggiore, a questo punto, non è perdere +0,0003: è un fuori tempo nell'esecuzione finale.

## Conclusione

Il cambio di composizione del test ha trasformato la numerica da questione di pulizia a leva principale. Un dettaglio lo mostra bene: il comportamento migliore nelle quiete, cioè tenere ferma la memoria, il modello lo aveva imparato per caso, grazie a un arrotondamento a 16 bit (ipotesi delle note). Renderlo esplicito e uguale tra addestramento e kernel è la versione voluta della stessa cosa, e vale per ogni cella futura.

Nei giorni che restano verificare rende più che costruire. La domanda di ricerca con il serbatoio più grande, «corsa o tocco», ha una risposta da un'ora (la tabella diagnostica) che dice subito se vale la pena di continuare, anche dopo la gara.

## Fonti

L'elenco completo delle fonti consultate, comprese quelle non citate qui, è nelle quattro note in `/workspace/cx/research_notes/Idee per previsione libro ordini/`.

**Architetture ricorrenti e numerica**
- De e altri, Griffin / RG-LRU: https://arxiv.org/abs/2402.19427
- Orvieto e altri, LRU: https://ar5iv.labs.arxiv.org/html/2303.06349
- Feng e altri, minGRU: https://arxiv.org/abs/2410.01201
- Zucchet e Orvieto, crescita della memoria nelle ricorrenze: https://arxiv.org/abs/2405.21064
- Buitrago Ruiz e Gu, generalizzazione in lunghezza: https://arxiv.org/abs/2507.02782
- Narayanan e altri, parlato di lunga durata: https://arxiv.org/abs/1910.11455
- xLSTM 7B: https://arxiv.org/abs/2503.13427
- Documentazione PyTorch sulla precisione mista: https://docs.pytorch.org/docs/2.15/amp.html
- Codice Mamba: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py
- Codice RecurrentGemma: https://github.com/google-deepmind/recurrentgemma/blob/main/recurrentgemma/torch/layers.py
- Li e Alvarez, reti ricorrenti a interi: https://arxiv.org/abs/2101.05453
- Valin e altri, LPCNet a 8 bit: https://arxiv.org/abs/2202.11169
- Neil e altri, reti delta: https://arxiv.org/abs/1612.05571
- Mozer e altri, celle a tempo continuo: https://arxiv.org/abs/1710.04110
- ShiftKD, distillazione sotto spostamento: https://arxiv.org/abs/2312.16242

**Cambio di periodo e validazione**
- Wild-Time: https://ar5iv.labs.arxiv.org/html/2211.14238
- DomainBed: https://ar5iv.labs.arxiv.org/html/2007.01434
- TabReD: https://arxiv.org/html/2406.19380v4
- Cai e Ye, divisioni temporali: https://arxiv.org/html/2502.20260v2
- Teney e altri: https://arxiv.org/abs/2209.00613
- Kamath e altri, limiti di IRM: https://arxiv.org/abs/2101.01134
- Pareto IRM (V-REx con due ambienti): https://arxiv.org/abs/2206.07766
- Kumar e altri, fine-tuning e distorsione: https://arxiv.org/abs/2202.10054
- WiSE-FT: https://arxiv.org/abs/2109.01903
- TAFAS: https://arxiv.org/html/2501.04970v1
- ELF, correzione lineare sull'uscita: https://arxiv.org/abs/2502.12920
- Fentazi e altri, verifica dell'adattamento al test: https://arxiv.org/abs/2610.12232
- WILDS 2.0: https://arxiv.org/abs/2112.05090

**Gare simili**
- Grigoreva, Jane Street 2024, 8° posto: https://github.com/evgeniavolkova/kagglejanestreet/blob/master/solution.md
- Ricostruzione indipendente del 2° posto di Jane Street 2024: https://github.com/cweill/jane-street-causal-forecasting
- Riassunto delle soluzioni Jane Street 2024: https://2kkkkk.github.io/OneNotes/Kaggle/Jane%20street/%E6%80%BB%E7%BB%93.htm
- Ubiquant, 1° posto: https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy
- Optiver 2023, 1° posto (hyd): https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution
- Optiver 2021, 1° posto (nyanp): https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970
- dozken, appunti su Alfa Connectome: https://github.com/dozken/wunder/tree/main/challenge-3 e https://raw.githubusercontent.com/dozken/wunder/main/challenge-3/RESUME.md
- jy447, appunti su Alfa Connectome: https://jy447.github.io/
- Pagina ufficiale della gara: https://wundernn.io/connectome
- Regole (copia di un partecipante): https://raw.githubusercontent.com/dozken/wunder/main/challenge-3/wunder_docs/04_rules.md
- FAQ (copia di un partecipante): https://raw.githubusercontent.com/dozken/wunder/main/challenge-3/wunder_docs/07_faq.md

**Microstruttura e modelli per libri ordini**
- Sirignano, reti per libri ordini: https://arxiv.org/abs/1601.01987
- Sirignano e Cont, caratteristiche universali: https://arxiv.org/abs/1803.06917
- Dayri e Rosenbaum, tick grandi: https://arxiv.org/abs/1207.6325
- Cont e de Larrard: https://arxiv.org/abs/1104.4596
- Huang, Lehalle e Rosenbaum, modello queue-reactive: https://arxiv.org/abs/1312.0563
- Bodor e Carlier: https://arxiv.org/abs/2405.18594
- Zheng, Moulines e Abergel, salti di prezzo: https://arxiv.org/abs/1204.1381
- Lehalle e Neuman: https://arxiv.org/abs/1704.00847
- Aït-Sahalia e altri: https://www.nber.org/papers/w30366
- Huth e Abergel, lead-lag: https://arxiv.org/abs/1111.7103
- Lucchese, Pakkanen e Veraart: https://arxiv.org/abs/2211.13777
- Kolm, Turiel e Westray: https://econpapers.repec.org/RePEc:bla:mathfi:v:33:y:2023:i:4:p:1044-1081
- Prata e altri, LOBCAST: https://arxiv.org/abs/2308.01915
- Zhang, Zohren e Roberts, DeepLOB: https://arxiv.org/abs/1808.03668
- LOBERT: https://arxiv.org/abs/2511.12563
- TradeFM: https://arxiv.org/abs/2602.23784
