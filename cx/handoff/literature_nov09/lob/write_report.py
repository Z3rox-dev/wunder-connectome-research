import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

papers = [
    {
        "id": "lucchese_deepvol",
        "title": "The Short-Term Predictability of Returns in Order Book Markets: a Deep Learning Perspective",
        "authors": "Lorenzo Lucchese, Mikko Pakkanen, Almut Veraart",
        "year": 2024,
        "url": "https://arxiv.org/html/2211.13777v3",
        "publication_url": "https://doi.org/10.1016/j.ijforecast.2024.02.001",
        "version_read": "arXiv v3, 8 ottobre 2023",
        "sections_read": ["2.3.2", "2.4.1", "3.2.1", "4.1-4.3"],
        "evidence": "deepVOL rappresenta volumi per distanza fisica in tick dal mid, inserendo zeri nei tick vuoti. Su dieci azioni e nove orizzonti, la Tabella 5 include OFI L2 nel model confidence set al 99% nell'89% dei casi, deepVOL L2 nell'84%, L3 nell'86%. Non dimostra superiorità netta di deepVOL su OFI. Le varianti multi-orizzonte migliorano le corrispondenti singole. Il confronto usa classificazione di rendimenti, non Pearson pesata.",
        "challenge_mismatch": "Qui le componenti Unmix non sono livelli fisici ordinati: LBN 31/10 documenta il ciclo 5→0→2→6→8→3→5. Mancano una mappa affidabile componente→prezzo e gli zeri dei tick vuoti. Non si può chiamare deepVOL una convoluzione arbitraria sui componenti. Gli ausiliari multi-orizzonte sono già chiusi.",
        "local_overlap": ["LIBRO_NERO.md:50", "LIBRO_NERO.md:184", "LIBRO_NERO.md:211", "LIBRO_NERO.md:223"],
        "inference_cpu": "Una griglia realmente disponibile costerebbe O(L+W) per aggiornamento; ricostruirla qui non è un'operazione definita. Nessun benchmark CPU trasferibile dal paper.",
        "decision": "Non proporre training deepVOL; premessa di ricostruibilità assente."
    },
    {
        "id": "cont_crossimpact",
        "title": "Cross-impact of order flow imbalance in equity markets",
        "authors": "Rama Cont, Mihai Cucuringu, Chao Zhang",
        "year": 2023,
        "url": "https://arxiv.org/pdf/2112.13213",
        "publication_url": "https://doi.org/10.1080/14697688.2023.2236159",
        "version_read": "PDF arXiv, 41 pagine; copia e testo locale in sources/",
        "sections_read": ["2", "3.3, Tabelle 5-7", "4.1-4.3, Tabelle 8 e 11"],
        "evidence": "Integra OFI multilivello e confronta impatto contemporaneo e previsione futura. Per il contemporaneo, R² 83,83% proprio contro 83,62% con altri strumenti. Per il futuro usa bucket fisici di un minuto, lag 1–30 minuti, fit sugli ultimi 30 minuti e LASSO cross-asset. La Tabella 8 riporta R² negativi, −0,36 proprio e −0,10 cross-asset integrato. Migliorare il contemporaneo non equivale a prevedere il futuro.",
        "challenge_mismatch": "Due strumenti e target a eventi, non un universo azionario con clock fisico sincronizzato. Refit oltre il confine di sequenza non consentito. L'OFI, lead-lag i1 e le co-occorrenze hanno già controlli negativi locali; questo studio non riapre tali prove.",
        "local_overlap": ["LIBRO_NERO.md:50", "LIBRO_NERO.md:176", "LIBRO_NERO.md:220", "research_round3/RISULTATI.md:31", "research_round3/microstructure/REPORT.md"],
        "inference_cpu": "OFI e un filtro lineare su due strumenti sarebbero economici, O(LK). La regressione rolling e la sincronizzazione del paper sono un protocollo diverso; nessun costo locale misurato.",
        "decision": "Scartare riproposizione di flussi/cross-asset sotto nuovo nome."
    },
    {
        "id": "briola_microstructure",
        "title": "Deep Limit Order Book Forecasting: A microstructural guide",
        "authors": "Antonio Briola, Silvia Bartolucci, Tomaso Aste",
        "year": 2025,
        "url": "https://arxiv.org/html/2403.09267v4",
        "publication_url": "https://doi.org/10.1080/14697688.2025.2522911",
        "version_read": "arXiv v4, 4 giugno 2024",
        "sections_read": ["4", "5", "6", "7.1-7.2"],
        "evidence": "DeepLOB usa finestre 100×40; training con massimo 5.000 campioni per classe/giorno, test completo. Quindici azioni, tre anni, orizzonti 10/50/100 aggiornamenti e soglia un centesimo. La categoria large-tick dipende da spread/tick, non dal tick numerico assoluto. Risultati e precisione cambiano con classe, orizzonte e soglia di confidenza; una buona classificazione non dimostra eseguibilità economica. Non presenta un'ablation isolata del sottocampionamento.",
        "challenge_mismatch": "Qui la metrica e il target sono fissati. Bilanciare classi senza compensazione cambierebbe il rischio desiderato. I regimi r0–r3 non sono automaticamente le categorie microstrutturali del paper. Finestre indipendenti e stato streaming sono diversi.",
        "local_overlap": ["LIBRO_NERO.md:66", "LIBRO_NERO.md:221", "research_round2/joint_head/experiment.py:45", "handoff/nov09_pipeline/train_interleave.py"],
        "inference_cpu": "Un cambiamento solo al campionamento della loss non aggiunge costo d'inferenza. Riutilizzare finestre DeepLOB a ogni riga richiederebbe invece un kernel dedicato, senza tempo certificato.",
        "decision": "Utile per distinguere protocolli, non prova che thinning o bilanciamento migliorino questa challenge."
    },
    {
        "id": "hlob",
        "title": "HLOB – Information Persistence and Structure in Limit Order Books",
        "authors": "Antonio Briola e coautori",
        "year": 2025,
        "url": "https://arxiv.org/html/2405.18938v2",
        "publication_url": "https://doi.org/10.1016/j.eswa.2024.126078",
        "version_read": "arXiv v2",
        "sections_read": ["3", "4.1-4.3", "5.1, Tabelle 3-4"],
        "evidence": "Costruisce un grafo TMFG da informazione mutua dei venti volumi, discretizzati per giorno; usa clique di 2–4 nodi e LSTM. Su 15 azioni×3 anni, a orizzonte 10 vince in 73,3% dei casi secondo la somma F1+MCC+pT. Confronta nove architetture; il training è bilanciato. I 0,16 ms riportati non sono una misura del nostro percorso CPU streaming.",
        "challenge_mismatch": "Un grafo non richiede un ordine lineare dei componenti, ma una MI stabile dei componenti mescolati può riflettere solo trasformazione e regime. Il nostro encoder può già apprendere interazioni dense. Nessuna dimostrazione che una topologia non supervisionata preservi proprio il segnale residuo utile.",
        "local_overlap": ["LIBRO_NERO.md:199", "LIBRO_NERO.md:211", "research_round3/RISULTATI.md:29", "research_round3/RISULTATI.md:43"],
        "inference_cpu": "Un piccolo modulo su archi/clique può essere O(E d), ma la rete completa ha storia a finestra. Nessun tempo in microsecondi stimato senza implementazione; il costo non si deduce dai parametri.",
        "decision": "Prior basso: ammissibile solo una diagnosi di topologia e valore predittivo condizionale, non nuovo backbone ora."
    },
    {
        "id": "tlob",
        "title": "TLOB: A Novel Transformer Model with Dual Attention for Price Trend Prediction with Limit Order Book Data",
        "authors": "Leonardo Berti, Gjergji Kasneci",
        "year": 2025,
        "url": "https://arxiv.org/html/2502.15757v3",
        "version_read": "arXiv v3, 7 maggio 2025",
        "sections_read": ["4", "5.1-5.2", "6", "7.5-7.6, Tabella 9"],
        "evidence": "Alterna attenzione temporale e fra feature. L'ablation FI-2010 a h=20 dà F1 82,68 completo, 78,96 senza attenzione spaziale, 79,20 senza temporale. FI-2010 mantiene etichette storiche; Tesla/Intel separano smoothing e orizzonte, mantenendo anche media passata. La soglia legata allo spread cambia radicalmente il compito. Il confronto non identifica un vantaggio sul target della challenge né un limite informativo generale.",
        "challenge_mismatch": "F1 a tre classi con smoothing non è Pearson dei due target a eventi. Il numero elevato su FI-2010 non è uno score obiettivo qui. Transformer, convoluzioni causali e attenzione agli eventi sono già stati testati con controlli locali.",
        "local_overlap": ["LIBRO_NERO.md:206", "LIBRO_NERO.md:210", "research_round2/RISULTATI.md:27", "research_round3/RISULTATI.md:29"],
        "inference_cpu": "Attenzione con cache richiede almeno O(Td) per riga per la parte temporale, più proiezioni e attenzione spaziale; attenzione su finestra completa senza cache è peggiore. Non esiste porting CPU certificato qui.",
        "decision": "Non riaprire Transformer sulla sola forza del benchmark FI-2010."
    },
    {
        "id": "lee_duration",
        "title": "Forecasting Duration in High-Frequency Financial Data Using a Self-Exciting Flexible Residual Point Process",
        "authors": "Kyungsub Lee",
        "year": 2026,
        "url": "https://onlinelibrary.wiley.com/doi/10.1002/for.70209",
        "publication_url": "https://doi.org/10.1002/for.70209",
        "version_read": "testo integrale pubblicato, 27 agosto 2026",
        "sections_read": ["4.1-4.5, Tabelle 1-4"],
        "evidence": "Modella durata tra variazioni del mid di un tick, con dinamica autoeccitante e residui Gamma/Burr. Su AAPL dicembre 2022 stima sugli ultimi 5.000 eventi e predice i 100 successivi. SE-Burr migliora rRMSE 1,8386→1,8033 rispetto a Hawkes esponenziale; R² 0,0782→0,1134. Non è migliore su tutte le metriche: Gamma raggiunge R² 0,1374. Flessibilità distributiva e accuratezza puntuale non coincidono.",
        "challenge_mismatch": "Il bersaglio è una durata fisica, non direzione o t0/t1. a0 trasformato non equivale ai secondi originali. Decadimento temporale e occ ausiliario sono già testati. Il miglioramento di fit della durata da solo non autorizza un nuovo modello di prezzo.",
        "local_overlap": ["LIBRO_NERO.md:223", "LIBRO_NERO.md:91", "train.py:556"],
        "inference_cpu": "Uno stato esponenziale può essere O(1), ma stima rolling e distribuzione flessibile aggiungono lavoro. Un ausiliario rimosso all'export costerebbe zero in inferenza.",
        "decision": "Non riaprire semplici timer, Hawkes o GRU-D. Eventuale joint hazard/direzione richiede prima evidenza condizionale nuova."
    },
    {
        "id": "survival_fill",
        "title": "Deep Attentive Survival Analysis in Limit Order Books: Estimating Fill Probabilities with Convolutional-Transformers",
        "authors": "Álvaro Arroyo, Álvaro Cartea, Fernando Moreno-Pino, Stefan Zohren",
        "year": 2024,
        "url": "https://arxiv.org/html/2306.05479",
        "publication_url": "https://doi.org/10.1080/14697688.2023.2286351",
        "version_read": "arXiv v1, 8 giugno 2023",
        "sections_read": ["4-6", "7.1-7.2", "Appendici G e I"],
        "evidence": "Stima distribuzioni di tempo al fill con likelihood censurata, encoder convoluzionale/Transformer e decoder monotono. Confronta MLP, CNN, LSTM e metodi survival su nove azioni; per AAPL ordini ipotetici, T=500, negative RCLL 3,171 contro 3,701 LSTM. Abla la dimensione del kernel e confronta OFI. La censura distingue ordine non ancora eseguito da evento osservato; il target è tempo al fill.",
        "challenge_mismatch": "Non osserviamo identificativi/posizioni degli ordini né fill target. L'unica possibile analogia riguarda una likelihood censurata del prossimo evento di quota: non trasferisce automaticamente la direzione né sostituisce il target ufficiale. Le teste aux4+occ sono già nulle su cinque coppie.",
        "local_overlap": ["LIBRO_NERO.md:223", "research_round2/RISULTATI.md:55"],
        "inference_cpu": "L'encoder a finestra non ha costo certificato qui; una testa ausiliaria rimossa dopo training non aggiungerebbe inferenza. Non proporre il Transformer del paper.",
        "decision": "Solo motivazione metodologica per censura/obiettivi congiunti; prior basso dopo aux4+occ."
    },
]

hypotheses = [
    {
        "id": "H1_event_loss_sampling",
        "status": "deprioritizzata; nessuna sonda eseguita o autorizzata ora",
        "mechanism": "Campionare il termine CE per tratti a target costante e fasce di età dell'evento, mantenendo il forward streaming completo. Cambia la distribuzione del rumore del gradiente, non il rischio medio CE. Non aggiunge informazione e non può ridurre per definizione la varianza rispetto al gradiente completo dello stesso batch.",
        "novelty_boundary": "qdw modifica il peso atteso delle quiete; random-window modifica contesto; IL alterna coorti di sequenze. Qui resterebbero invariati stato, chunk, ordine sequenze, LR, Pearson e pesi attesi. PPS con pesi inversi è già presente nel round2/joint_head su backbone congelato: la sola novità residua è stratificazione per evento durante end-to-end.",
        "construction": "Sia r_i=(0.1+pm_i)*warm_i il peso CE originale, e C_s uno strato dentro il chunk. R_s=sum_i_in_s r_i; estrarre j_s con q_i=r_i/R_s. CE_hat=sum_s R_s*CE(j_s)/sum_i r_i. Il denominatore rimane quello completo. Con più estrazioni usare media per strato. Pearson e MSE restano completi: il rapporto Pearson ricalcolato su momenti campionati non è unbiased. Non sostituire pm con una nuova stima.",
        "cheap_probe_if_reopened": "Solo Train, senza optimizer update: contare numero/peso degli eventi per chunk e varianza fra estrazioni delle derivate CE sui logits congelati, confrontando campionamento uniforme a pari righe e campionamento per evento. Prima CPU su pm/target; logits solo da artefatti già disponibili o da successiva autorizzazione. Testare numericamente E[CE_hat] e E[grad_logits] contro valori completi. Non leggere V2 per scegliere bin o densità.",
        "falsification": "Scartare se ripetizione delle etichette non implica correlazione delle derivate, se eventi dominanti conservano pesi enormi, o se lo schema aggiunge solo rumore senza beneficio rispetto al thinning uniforme. Anche una riduzione contro thinning uniforme non prova vantaggio contro uso completo: serve poi controllo end-to-end, ora non prioritario.",
        "inference_cpu": "Zero costo aggiuntivo, stessa rete. Nessun risparmio garantito nel training poiché il forward completo è conservato.",
        "why_not_train_now": "Nessun paper letto isola questo intervento; prior basso e precedente PPS. Decisione root: non eseguire sonda, dare priorità a R-Drop."
    },
    {
        "id": "H2_joint_marked_survival",
        "status": "condizionale, non raccomandata per training ora",
        "mechanism": "Distribuzione congiunta di tempo al prossimo cambio e direzione, con censura all'estremità osservabile, come ausiliario della rete. La differenza da occ+aux4 sarebbe la dipendenza probabilistica fra tempo e direzione, non un nuovo timer o un'altra loss di direzione isolata.",
        "novelty_boundary": "Aux4+occ già nullo su cinque coppie LE8T; testa congiunta t0/t1 già negativa su backbone congelato. Una semplice testa hazard, nuovi bin temporali o un miglior fit della durata non costituiscono da soli riapertura giustificata.",
        "cheap_probe_if_reopened": "Su stati congelati Train/hold già disponibili, confrontare likelihood censurata congiunta con fattorizzata, stessa capacità e budget. La direzione è ottenibile dal successivo evento osservato per costruire supervisioni di training; eventi oltre confine restano censurati. Richiedere incremento della direzione condizionata alla storia, non solo del fit marginale del tempo. Nessuna acquisizione GPU eseguita.",
        "falsification": "Se l'interazione tempo×direzione non migliora fuori fitting rispetto a due teste equivalenti, chiudere. Un oracolo che conosce il tempo futuro non è prova di recuperabilità causale. Non promuovere solo NLL o AUC: l'eventuale controllo finale deve migliorare la metrica originale, con tutti i regimi.",
        "inference_cpu": "Zero se ausiliario eliminato. Se usato nel decoder, costo proporzionale ai bin e nuova verifica CPU obbligatoria.",
        "why_not_train_now": "Forti precedenti locali negativi; i paper modellano durata/fill, non dimostrano guadagni sui nostri target."
    },
    {
        "id": "H3_graph_components",
        "status": "bassa priorità; deepVOL fisico scartato",
        "mechanism": "Inductive bias su un grafo di dipendenza dei componenti, senza attribuirgli prezzi o ordine lineare. Servirebbero interazioni non lineari sparse, non una semplice matrice A*x prima di un layer lineare, che sarebbe assorbibile nei pesi già esistenti.",
        "novelty_boundary": "L'assenza di ordine fisico invalida deepVOL/DeepLOB diretto ma non ogni grafo. Tuttavia encoder strutturati più grandi, flussi, attenzione eventi e Unmix supervisionato sono già negativi. Un grafo è nuovo solo come vincolo verificabile sulle interazioni, non come nome di una rete più grande.",
        "cheap_probe_if_reopened": "CPU, due sottoinsiemi Train disgiunti per sequenza: misurare stabilità degli archi condizionando per regime e controllare con shuffle per sequenza. Un secondo filtro deve misurare valore residuo dei termini di interazione rispetto a controllo denso di pari capacità su hold; MI stabile da sola non basta. Nessuna sonda eseguita.",
        "falsification": "Scartare se grafo dipende dal giorno/regime, rappresenta solo correlazioni del demixing, o non supera il controllo denso. Non dedurre prezzi da cicli, e non usare performance HLOB come previsione quantitativa di guadagno locale.",
        "inference_cpu": "Potenzialmente O(E*d) per riga in un piccolo modulo; costo reale sconosciuto. Evitare finestra HLOB completa e non aggiungere una famiglia costosa alla submission senza beneficio confermato.",
        "why_not_train_now": "Nessuna evidenza causale residua; prior inferiore a controlli di regolarizzazione senza nuovo percorso d'inferenza."
    }
]

report = {
    "date_utc": "2026-11-09",
    "scope": "Ricerca primaria LOB/microstruttura: sette lavori letti oltre abstract, nessun training/GPU o codice esterno eseguito.",
    "conclusion": "Nessun metodo della letteratura LOB esaminata giustifica oggi una campagna nuova prima dei controlli già pianificati. Tre ipotesi distinte restano formulabili ma hanno prior basso e gate di falsificazione; nessuna è promossa. Questo è un verdetto di priorità sperimentale, non un limite informativo assoluto.",
    "local_sources_reviewed": [
        "/workspace/PROMPT_NUOVO_AGENTE_11-09.md",
        "/workspace/cx/LIBRO_NERO.md",
        "/workspace/cx/research_round2/RISULTATI.md",
        "/workspace/cx/research_round3/RISULTATI.md",
        "/workspace/cx/research_round3/microstructure/REPORT.md",
        "/workspace/cx/research_round2/joint_head/experiment.py",
        "/workspace/cx/handoff/nov09/RESULTS.txt",
        "/workspace/cx/handoff/nov09_data/combined_final.json",
        "/workspace/cx/train.py",
        "/workspace/cx/common.py"
    ],
    "nov09_context": {
        "baseline_le8t8_all": 0.6935795483,
        "baseline_le8t8_v2": 0.6903386600,
        "new_16_own_v2": 0.6908348833,
        "new_24_own_v2": 0.6908384343,
        "new_24_own_v2_delta": 0.0004997743,
        "new_24_own_v2_delta_ci95": [0.00006768, 0.00092284],
        "interpretation": "FP32 reale, Unmix FP32, maschera CYF e interleaving non hanno confermato singolarmente un salto >=.002. Il combinato24 non è un controllo a pari membri/costo. Export24 è misto: sedici nuovi FP32 e otto storici BF16. Gli stessi split sono stati osservati molte volte; gli IC per sequenza non incorporano ricerca multipla o variabilità fra nuovi training."
    },
    "benchmark_precision_notes": [
        "Non confrontare F1/accuracy a tre classi con Pearson pesata globale dei nostri target.",
        "Non chiamare previsione una regressione OFI→rendimento contemporaneo: il paper cross-impact separa le due analisi.",
        "Smoothing, soglia, clock e subsampling cambiano il compito; un risultato alto su FI-2010 non identifica un'architettura vincente qui.",
        "Small/large tick nella letteratura è relativo a spread/tick; i valori numerici dei nostri quattro regimi non sostituiscono questa definizione.",
        "V1/V2 sono split casuali per sequenza dello stesso blocco Valid successivo a Train, non due periodi cronologici distinti.",
        "I paper non certificano BF16/FP32, batch/chunk e kernel del nostro evaluator. I nuovi confronti devono mantenere precisione e shape omogenee, dopo la correzione AMP nov09.",
        "Le misure di runtime su GPU/HPC o batch non certificano il vincolo CPU singola della challenge.",
        "Correlazioni .997–.998 tra modelli limitano la diversità della famiglia misurata; non dimostrano assenza di bias condiviso o di qualunque segnale causale."
    ],
    "papers": papers,
    "hypotheses": hypotheses,
    "not_promoted": [
        "DeepVOL su un asse inventato dei componenti Unmix",
        "Transformer/attenzione duale solo perché migliore su FI-2010",
        "OFI, lead-lag o co-occorrenze già provate",
        "Durata fisica/Hawkes/GRU-D o prossimo evento rinominati",
        "Bilanciamento eventi senza inverse probability",
        "Campionamento della Pearson con promessa falsa di obiettivo preservato",
        "Altri ensemble più grandi come prova di meccanismo"
    ],
    "next_action": "Nessuna sonda LOB ora. Parent ha scelto la review indipendente del nuovo esperimento R-Drop."
}

(OUT / "REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
parts = [
    "RICERCA LOB / MICROSTRUTTURA — 9 NOVEMBRE 2026\n",
    report["scope"],
    report["conclusion"],
    "\nCONTESTO LOCALE\n" + report["nov09_context"]["interpretation"],
    "LE8T8 V2 0,6903386600; combinato24 own V2 0,6908384343, delta +0,0004997743, IC95% [+0,00006768; +0,00092284]. Questi numeri descrivono complementarità a più membri, non superiorità di una nuova ipotesi.",
    "\nSETTE FONTI PRIMARIE — METODI, RISULTATI E TRASFERIBILITÀ"
]
for p in papers:
    parts += [
        "\n" + p["id"] + " — " + p["title"] + " (" + str(p["year"]) + ")",
        p["authors"], p["url"], "Versione letta: " + p["version_read"],
        "Sezioni: " + ", ".join(p["sections_read"]),
        "Evidenza del paper: " + p["evidence"],
        "Mismatch locale: " + p["challenge_mismatch"],
        "Precedenti: " + "; ".join(p["local_overlap"]),
        "CPU: " + p["inference_cpu"], "Decisione: " + p["decision"]
    ]
parts += ["\nTRE IPOTESI FALSIFICABILI, NESSUNA PROMOSSA"]
for h in hypotheses:
    parts += ["\n" + h["id"] + " — " + h["status"]]
    for key, label in [
        ("mechanism", "Meccanismo"), ("novelty_boundary", "Novità residua"),
        ("construction", "Definizione"), ("cheap_probe_if_reopened", "Sonda solo se riaperta"),
        ("falsification", "Falsificazione"), ("inference_cpu", "CPU"),
        ("why_not_train_now", "Motivo per non allenare ora")
    ]:
        if key in h:
            parts += [label + ": " + h[key]]
parts += ["\nPRECISIONE DEI CONFRONTI"] + ["- " + s for s in report["benchmark_precision_notes"]]
parts += ["\nVERIFICHE LOCALI LETTE"] + report["local_sources_reviewed"]
parts += ["\nPROSSIMA AZIONE\n" + report["next_action"]]
(OUT / "REPORT.txt").write_text("\n\n".join(parts) + "\n")
print(json.dumps({"papers": len(papers), "hypotheses": len(hypotheses), "txt": str(OUT / "REPORT.txt"), "json": str(OUT / "REPORT.json")}, ensure_ascii=False))
