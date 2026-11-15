# Fase 6 — Stati c0/c1/c2 per finestra (tick grande)

Script: s1_windows.py (stati per finestra + descrittori), s3_events.py/s6_leadlag.py (i1→i0), s4/s5 (righe valutate + relazioni),
s7/s8 (correzioni per stato), s9_router.py (instradamento per finestra contro per sequenza). Figura: stati_lungo_sequenza.png.
Modello di riferimento: forensic_base (8 LE8T solo-train, tutta la validazione fuori campione), tick grande .4437, globale .6933.

1. La PCA+KMeans di markets_label.py ricostruita riproduce lt_cluster al 100% (train e valid) sulla prima finestra.
2. [NUOVO] Lo stato cambia DENTRO la sequenza (finestre di 2000 righe, passo 1000):
   - train: 65% delle sequenze cambia stato almeno una volta; persistenza alta (stessa finestra a 2000 righe: .84/.81/.65 contro base .56/.23/.21; a 18000 righe .78/.72/.55); stato iniziale = finale 72%.
   - validazione: 96% delle sequenze cambia stato; persistenza bassa (.54/.50/.69 a 2000 righe, base .32/.16/.52); iniziale = finale 48%; durata media 2,9/2,7/4,2 passi contro 6,8/5,8/3,9 in train.
   → nel periodo recente gli stati si alternano molto più spesso; l'etichetta "per sequenza" (prime 2000 righe) descrive male il resto della sequenza.
3. [NUOVO] Che cosa sono (medie per finestra, valid; train simile):
   - stato 0 "calmo": i1 cambia prezzo 7,5% righe, i0 cambia quota 9%, corse 54–58% del peso;
   - stato 1 "i1 attivo, orologio lento": i1 cambia prezzo 22%, volumi i1 45%, a0/a2/a3 alti (righe lontane nel tempo), a7 bassissimo, più righe valutate (25%), corse 56–61% del peso;
   - stato 2 "i0 tremolante veloce": i0 cambia quota 35% delle righe, righe ravvicinate, spread>1 nel 21%, |y| piccolo, corse solo 19–32% del peso (dominano i tocchi), poche righe valutate (7%).
   Sono descrittori del flusso di eventi (chi genera le righe e quanto velocemente), non informazione sul prezzo futuro.
4. Le relazioni non cambiano tra stati: pendenza di direzione su squilibrio −1,45…−1,52 (r −.38…−.43) in tutti; momento ~0 (stato 2 +.04); attività i1 ~0. Il modello è calibrato in ogni stato (pendenza y su previsione .99/1,00/1,00).
5. WP del modello per stato causale (stato delle 2000 righe precedenti): stato 0 .470, stato 1 .412, stato 2 .456, righe <2000 .395. Peggio: stato 1 persistente (1→1 .400). Le righe dove lo stato è appena cambiato NON sono più difficili (.457 contro .444).
6. [NUOVO] Lead-lag i1→i0: la direzione del prossimo cambio quota di i0 è prevedibile dai cambi precedenti di i0 (AUC .965, è il tremolio avanti-indietro); aggiungere l'ultimo cambio di prezzo di i1 (vettore di 22, per fasce di età) porta +.0003 AUC; i1 da solo AUC .502 (stato 1: .507; età 2–10 righe .523). Nessun flusso di informazione i1→i0 utile, nemmeno nello stato in cui i1 è attivo.
7. Correzioni causali per stato (stima su una metà, verifica sull'altra): scala per stato −.0012 globale, stato × segnali −.007, + ultimo cambio i1 −.008; le correlazioni tra residuo e segnali cambiano segno tra V1 e V2 (es. stato 1, n. cambi i1: +.069/−.088) → rumore di sequenza. Le intercette per stato sono instabili tra metà (stato −1: −.15 contro +.13).
8. [NUOVO] Instradamento LRU per FINESTRA invece che per sequenza (3 LRU solo-train contro 3 minGRU solo-train): per sequenza (c1→LRU) +.0031 sul tick grande, per finestra (stato 1→LRU) solo +.0016, e i due giudici V1/V2 discordano (−.0026/+.0057). Il vantaggio LRU sta soprattutto nelle prime 2000 righe (+.018) e nello stato 1 (+.007), ed è quasi tutto in V2. La media semplice minGRU+LRU (+.0030) vale quanto il router. L'instabilità dello stato in validazione spiega perché il router per sequenza era fragile, ma il router per finestra non lo ripara.
9. Non fatto: stati analoghi nei tick piccoli (punto facoltativo).

Verdetto: c0/c1/c2 sono stati del flusso di eventi che si alternano dentro le sequenze, molto più spesso nel periodo recente. Il modello li riconosce già da solo (calibrato in ogni stato); nessuna informazione nascosta legata allo stato, né da i1, né da correzioni per stato.
