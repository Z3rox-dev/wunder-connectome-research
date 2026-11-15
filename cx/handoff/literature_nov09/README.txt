RICERCA SCIENTIFICA, CHALLENGE E PROVE — 9 NOVEMBRE 2026

Stato: ricerca e prove controllate completate. Nessun metodo ha mostrato un
miglioramento robusto sulla ricetta forte, né una leva dell'ordine +0.002.
24 training riusciti e 32 nuove cache canoniche full-valid per R-Drop/DAE,
oltre alle predizioni dello screen replay, che usa soltanto V1.
Risultati completi: RESULTS.txt, summary.json e campaign_manifest.json.
Nessun nuovo pacchetto o punteggio pubblico ottenuto in questa campagna.
La submission di riferimento resta RT80,
record storico RT70a 0.66854. Non confondere score locali e leaderboard.
La homepage ufficiale, consultata il 9 novembre, mostra il leader pubblico a
0.6765 (arrotondato a 4 decimali): distanza indicativa dal record circa 0.008.
Fonte https://wundernn.io/ . La classifica finale è separata e non disponibile
durante questa ricerca. Un piccolo incremento locale non dimostra la vittoria.

Percorso della ricerca
Sintesi critica: RESEARCH_SYNTHESIS.txt. Inventario verificato: 23 lavori
accademici citati con diversa profondità di lettura, 14 schede di challenge
(13 esterne e Connectome; Numerai è continuativo), 53 URL nel catalogo esteso.
Non è una revisione esaustiva di tutta la letteratura né una replica di 23 paper.
1. Audit del lavoro precedente: novelty_audit.txt. Sono stati inclusi i round2
   e round3, oltre al Libro Nero, evitando duplicazioni nascoste nel riepilogo.
2. Letteratura LOB/microstruttura: lob/REPORT.txt e REPORT.json, sette fonti
   primarie con metodi, ablation, differenze rispetto ai nostri dati e costi.
3. Letteratura sulle loss, normalizzazione e gradienti: methods/RESEARCH.txt,
   bibliography.json e general_methods_review.txt. Nessun risultato di un altro
   benchmark viene presentato come incremento atteso su Connectome.
4. Challenge simili: challenge_review.txt/.json, dodici schede, più due nel
   supplemento challenge_supplement.txt/.json (Numerai e JPX). Fonti ufficiali,
   attribuzioni dei piazzamenti, metriche e codice disponibile sono distinti
   dalle dichiarazioni degli autori e dalle soluzioni non recuperate.
5. Codice pubblico: root_repo_review.json e js20_ae_audit.txt. Commit e licenze
   registrati; nessun dataset/peso esterno importato. Le idee selezionate sono
   implementate in moduli isolati; nessuna soluzione di partecipanti correnti
   viene riutilizzata.
6. Audit produzione: rt80_fstep_weight_audit.txt/.json. I pesi effettivi RT80
   corrispondono ai cinque checkpoint verificati; la rifinitura usa floor .1,
   non zero come riportava il brief. Brief e registri corretti, core invariato.
   PRODUCTION_TRANSFER_PLAN.txt descrive il trasferimento condizionato a un
   guadagno confermato: genealogia pulita, distillazione, export e prova CPU.
   Non sono stati creati teacher o pacchetti sulla sola plausibilità del metodo.

Ipotesi sottoposte a prova
- R-Drop: due viste con output dropout e KL simmetrica, contro le stesse due
  viste senza KL. Quattro semi per braccio, training completo Train-only.
  Protocollo e test numerici: rdrop/. Valutazione preregistrata: rdrop/evaluation/.
  Completato: V2 candidato-controllo +.000411 BF16 / +.000426 FP32, ma contro
  LE8T4 omogeneo +.000053 / -.000125. Tutti gli IC primari includono zero,
  due semi positivi e due negativi. Nessuna leva dell'ordine +.002, nessuna
  promozione al trasferimento. Dettagli: rdrop/evaluation/rdrop_final.txt/.json.
- Credito del gradiente oltre il confine TBPTT: sonda a pesi fissi con forward
  bit-identico, poi screen su quattro coppie di parent (una epoca, solo V1).
  Protocollo, sonde e gate: methods/SCREEN_PROTOCOL.txt e TBPTT_RESULTS.txt.
  Screen completato: quattro delte positive, ma ensemble +0.000085 sul controllo
  (IC95 [-0.000136,+0.000304]) e -0.000009 sui parent. Gate non superato;
  nessuna promozione al training completo e nessuna nuova valutazione V2.
- Denoising supervisionato ispirato al vincitore Jane Street: stesso rumore
  nei due bracci, ricostruzione aggiunta soltanto nel candidato. Decoder usato
  solo in training. Adattamento esplicito, non replica letterale: dae/.
  Completato: V2 candidato-controllo -.001188 BF16 / -.000977 FP32; contro
  LE8T4 omogeneo -.001461 / -.001456. Quattro semi su quattro peggiorano;
  gli IC del confronto omogeneo includono appena zero. Nessuna promozione
  per questa ricetta; non è una prova contro ogni possibile autoencoder.
  Dettagli: dae/evaluation/dae_final.txt/.json.

Interpretazione
Le nuove ipotesi devono battere sia il proprio controllo abbinato sia la ricetta
forte esistente. Le medie delle previsioni precedono il calcolo della metrica.
Guida dettagliata ai confronti e ai limiti: READOUT_GUIDE.txt.
BF16 e FP32 export sono valutati separatamente, con bs4/chunk1000 e provenance.
V2 è stato usato storicamente: il bootstrap per sequenza descrive l'incertezza
condizionata ai modelli, senza correggere l'intera ricerca multipla.

Operatività
Istanze esistenti dell'account, nessun nuovo noleggio, nessuna submission automatica
e nessuno spegnimento. DAE è stato eseguito sulla seconda RTX4090 già accesa, in ambiente
isolato: identità integrale dei nove file dati verificata tramite SHA256
(58,37 GB), ambiente Python/PyTorch copiato con versioni identiche. Evidenze in
remote_setup/. Il confronto remoto/locale su 40 aggiornamenti per braccio ha
dato loss, pesi, gradienti, RNG, stato ed eval identici al bit. I vecchi workspace
e ambienti remoti restano invariati. Nella fase parallela un training per GPU;
i risultati remoti sono stati importati con hash e status pubblicato per ultimo.
Training gestiti da supervisor con limiti, guardie e log persistenti.
Un tentativo R-Drop alpha0 è fallito prima del primo eval per errore CUDA; log e
diagnosi sono conservati, senza contarlo come esito predittivo. Code di training
ed evaluator conclusi; GPU libere, coda DAE locale mai avviata. I file PROTOCOL
e LAUNCH_READINESS conservano lo snapshot di preparazione; RESEARCH_SYNTHESIS
registra le ragioni scientifiche prima dei risultati. Lo stato finale è
nei rapporti e nei manifest citati sopra. Le istanze restano accese.
