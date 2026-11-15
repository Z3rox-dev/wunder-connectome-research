# Passaggio di consegne — sessione "Fable" (Claude-2), 13 novembre 2026, ore 19:30 GMT+2

## Obiettivo
Gara Wunder Fund "Alfa Connectome". Portare il punteggio pubblico del sito da **0,67294** (nostro record, 12° posto) a **0,676**. Scadenza invii: **15 novembre 23:59 UTC**. 5 invii al giorno: oggi ne restano 2, poi 5 il 14 e 5 il 15. L'utente carica a mano gli zip da `/workspace/` e riferisce punteggio e durata.

Servono circa **+0,003**. Io non li ho trovati: questo documento dice dove ho cercato, cosa ha risposto il sito e quali strade restano. Mettile in discussione, non darle per buone.

## Regole di lavoro dell'utente
- Rispondere in italiano, orari in GMT+2 (controllare sempre con `date -u` prima di scrivere un'ora).
- Solo lavoro che alza il punteggio; niente lamentele sui limiti, niente "non si può".
- Leggere `/workspace/cx/LIBRO_NERO.md` prima di proporre qualcosa e aggiornarlo a ogni esito confermato; `PLAN.md` è il registro condiviso con le altre sessioni (carbon/agy e Claude-1).
- Mai fermare o distruggere istanze Vast senza la parola dell'utente. Mai nominare fusioni di squadre.
- Non toccare le GPU di main e s2 (sono di agy). La macchina affittata r1 è nostra: al massimo 3 addestramenti insieme.
- Il disco di main è pieno (circa 300 MB liberi): non scriverci file grandi.
- Regolamento: **niente stato portato da una sequenza all'altra e niente apprendimento sul test tra sequenze** (descrizione dei dati, "Rules for your model"). L'utente ha scritto agli organizzatori per chiedere se è ammesso; **senza un sì scritto non si usa**. Se arriva la risposta, cambia tutto il quadro.

## Dove sta tutto
- Memoria della sessione: `/root/.claude/projects/-workspace/memory/` (parti da `top9-lever-hunt-nov13.md`, `r0-gate-research-round-nov13.md`, `student-level-judge-nov12.md`, `third-instance-r1.md`, `wl5-kernel-vnni-selftest.md`).
- Quaderno: `/workspace/cx/LIBRO_NERO.md` (le voci del 13 novembre in fondo contengono tutto ciò che segue, con i numeri).
- r1 (RTX 4090 affittata): `ssh -o BatchMode=yes -p 39559 root@154.68.174.226`, python `/venv/main/bin/python`, codice in `/workspace/cx/`. GPU libera in questo momento.
- Banco tempi Zen 4: `ssh -p 21730 root@ssh8.vast.ai`, `/root/k/zcheck.sh NOME` (aspetta `/root/k/NOME.zip`): accettazione completa di un pacchetto. **Ogni pacchetto va passato di lì prima di darlo all'utente.**
- Classifica pubblica: `https://api.wundernn.io/api/challenges/wnn33/participants/leaderboard?limit=300`; istantanee di fine ottobre in `/workspace/cx/lb_snapshots/`.

## Strumenti su r1 (`/workspace/cx/`)
- Giudice onesto (studenti addestrati su train + metà validazione, giudicati sull'altra metà mai vista): `cells.py REGIMI NOME…` (punteggio per regime × età della riga), `boot2.py BASE NOME…` (bootstrap appaiato per sotto-mercato del tick grande), previsioni in `/dev/shm/pred/`.
- Eseguire un pacchetto come fa il sito: `run_pkg_v2.py DIR NOME v2 14`.
- Costruire pacchetti: `build_gate.sh` (reti → zip), `patch_ro.py` (ritocchi della lettura nel checkpoint), `mkrow2.py` (regole per riga lato python: il motore legge a ogni passo il peso di ogni rete `Wf[m][reg]` e il peso tra le due letture `Wf[m][4+reg]`).
- Ricetta di riferimento dello studente onesto: il comando in `q_kr.sh` con `--kdreg 1.0,0.75,0.75,2.0` al posto di `--kdreg 16,4,1.5,2.0` (è `STW5T_s96`); catena di produzione: `ct3rest.sh`.

## Cosa c'è in produzione
RT105 = `submission_RT105_wlob5_r3pair_r0gate_ro_int8.zip`, **0,67294**, circa 50 minuti sul sito (limite 60).
- Tick più piccolo (r0): coppia di minGRU, con una rete WorldLOB5 affiancata al 50% nelle righe entro 100 righe dall'ultimo cambio di quotazione.
- Tick intermedi (r1, r2): una rete WorldLOB5.
- Tick grande (r3): 0,55 WorldLOB5 + 0,45 WorldLOB4.

Pronti e verificati, da caricare: `submission_RT105s_wlob5_fast_r0gate_ro_int8.zip` (variante veloce, circa 40 minuti, serve come candidato sicuro per la finale) e `submission_RT110_wlob5_r3pair_r0gatez_ro_int8.zip` (RT105 + una lettura migliore per la rete affiancata su r0: +0,0001 atteso, confronto senza rumore con RT105).
**Non caricare** RT106, RT107, RT107s, RT108, RT109, RT105q90: stessa famiglia di RT107, che il sito ha bocciato.

## Fatti che reggono (con misura)
- Sito ≈ giudice onesto − 0,024. I primi nove (0,6751–0,6767) valgono circa 0,700 onesto; noi 0,6965. È un divario di qualità del modello, non di trasferimento.
- Solo i cambi al modello consegnato arrivano al sito; cambi al solo maestro valgono zero.
- **I guadagni che in locale stanno nel sotto-mercato c1 del tick grande non arrivano mai** (cinque casi). L'ultimo, RT107, misurato senza rumore: locale +0,0004, sito −0,0003. Sulle righe "vecchie" del tick grande il test si comporta al contrario della validazione: lì l'unico giudice è il sito.
- Due addestramenti identici differiscono di 0,004 sul tick grande e 0,003 su r0: un seme solo non risolve differenze più piccole.
- Un pacchetto identico a uno già valutato, con una sola modifica deterministica, dà sul sito una misura senza rumore di seme. È lo strumento più preciso che abbiamo.

## Chiuso oggi (non rifare)
- Dati: colonne, etichette, maschera, tempi esatti, libro ricostruito ordine per ordine, posizione nella sequenza → nessuna informazione non usata.
- Ricetta degli studenti WorldLOB5: larghezza 256, 4 strati, 12 epoche, distillazione separata sulle due letture, distillazione ribilanciata sui tick piccoli, addestramento sulla sola lettura z, perdita pesata sulle quiete, memoria di addestramento doppia → nessuna batte il riferimento.
- Secondo modello affiancato su r1/r2; maschera "morbida" come giudice; taratura dell'ampiezza per periodo; adattamento dentro la sequenza.
- Architetture nuove di agy: WorldLOB6, 7 e il front-end di WorldLOB8 non battono WorldLOB5. Alle 19:26 agy ha promosso una nuova cella (`GatedDelta`) sul front-end WorldLOB5 ("WL5GD", pacchetto RT111 in preparazione): il guadagno dichiarato (+0,002 su r3, molto nelle righe vecchie) viene da un solo seme ed è dentro il rumore tra semi misurato oggi; gliel'ho scritto in `PLAN.md`. Va giudicato con due semi e fuori da c1, e i tempi vanno controllati (una coppia anche su r1/r2 sfora i 60 minuti).

## La leva dei primi nove: cosa so
Dalla storia della classifica: `baselinemax` è passato da 0,6688 a 0,6739 in **un solo invio** il 28 ottobre (11 invii in tutto), e cinque squadre ferme da settimane a 0,670–0,672 sono salite di 0,003–0,006 nei primi dodici giorni di novembre. Esiste quindi una leva discreta. Ipotesi, nessuna provata:
1. Apprendimento durante il test da una sequenza all'altra con etichette ricostruite. Sui nostri dati rende poco a un modello forte, ed è vietato salvo risposta contraria degli organizzatori.
2. La stessa informazione della nostra decodifica esatta, ottenuta con reti più grandi, partendo da una base migliore della nostra.
3. Un suggerimento passato su Discord tra il 28 ottobre e il 2 novembre. Discord richiede l'accesso: solo l'utente può guardarci, gliel'ho chiesto tre volte.

## Strade rimaste, in ordine di mia fiducia
1. **Risposta degli organizzatori** sull'apprendimento durante il test. Se è ammesso, costruirlo subito: le etichette si ricostruiscono dal libro con ritardo; va stimato prima in locale (modello solo-train adattato sulla validazione).
2. **Ricerca per coordinate sul sito, senza rumore**, sui pochi parametri liberi del pacchetto (pesi tra reti, lettura, ampiezza, quota e soglia del cancello su r0), una modifica per invio partendo da RT105. RT107 ha mostrato che una direzione perde 0,0003: la direzione opposta (più peso alla seconda rete e alla lettura a 15 bin nelle righe vecchie di r3) in locale costa 0,0002 e non è mai stata provata sul sito.
3. **WorldLOB8 di agy**, se batte WorldLOB5 al giudice onesto fuori da c1.
4. Idee non provate, a priori basse: reti di r0 con il front-end WorldLOB e cella minGRU; tabelle di lettura per età nei minGRU di r0; addestramento degli studenti su ingressi float32 puliti per r1/r2; pesi di maschera non causali per gli studenti (`handoff/nov09_eval/train_pm_cyf.npy`).
5. Uno sguardo davvero nuovo su cosa può dare +0,005 in un colpo a un modello già forte: è la domanda a cui non ho saputo rispondere.

## Scelta finale
Si scelgono pacchetti già valutati (2 secondo le note; l'esempio nell'API ne mostra 3: verificare sulla pagina), una volta sola e senza ripensamenti. Tenere un candidato veloce (circa 40 minuti) accanto al migliore: il sito oscilla fino al 25% sui tempi.
