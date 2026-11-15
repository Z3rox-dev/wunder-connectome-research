# Fase 7 — Dove si vince e dove si perde (anatomia fine dell'errore)
Base: media di 8 LE8T solo-train su tutte le righe valutate della validazione (3,53M righe, fuori campione), globale .6936 (metà 4+4: .6932/.6933).
Tabella per riga: build.py → tab.npz. Analisi: a1_decomp, a2_big, a2b_oracle (+a2b_small), a2c_dir, a3_time, a4_lagreg, a4_small_dir, a5_ceiling, a6_fam (*.txt).

## 1. Scomposizione esatta della metrica
rho = Σ_i w_i (y_i − ȳ)(p_i − p̄) / sqrt(Syy·Spp): contributo per riga c_i, la somma per segmento = la sua parte di rho.
Sensibilità di un segmento = 0,05·sqrt(Vy_s·Vp_s)/sqrt(Syy·Spp) (guadagno globale se la sua correlazione interna salisse di +.05 a varianza di previsione invariata).
| Cella | Peso % | Contributo a rho | Corr interna | +.05 interna → globale |
|---|---|---|---|---|
| t.125 | 28,3 | .301 | .809 | +.0146 |
| t.241 | 15,8 | .140 | .780 | +.0077 |
| G c2 | 20,1 | .083 | .463 | +.0058 |
| G c0 | 15,4 | .065 | .449 | +.0047 |
| t.469 | 8,3 | .059 | .740 | +.0038 |
| G c1 | 12,2 | .046 | .406 | +.0035 |
- [NUOVO] La sensibilità premia i tick piccoli: +.05 di correlazione sul .125 vale 4× lo stesso sul c1. Il tick grande pesa tanto ma, avendo varianza di previsione piccola, rende meno per unità di correlazione.
- Segmenti osservabili con sensibilità maggiore: t.125 età 5–19 (+.0033), t.125 età 0 e 2–4 (+.0029), G c2 età 20–99 (+.0026), t.125 età 20–99 (+.0026), t.241 età 5–19 (+.0023).

## 2. Tick grande: è un problema di DIREZIONE
- [NUOVO] Valore di conoscere ciascuna dimensione (tabella sulle uscite del modello + oracolo, V1↔V2): direzione +.168 globale, corsa/tocco +.020, k +.039; tutto insieme +.219. La direzione vale 8× la distinzione corsa/tocco.
- Il modello quasi non sa distinguere corsa da tocco (AUC .55 con |D|); sa la direzione con AUC .81 (accuratezza 78% delle righe, segno sbagliato sul 24% del peso). Oracolo del solo segno (scambiare p0,p1 dove sbaglia) = +.083 globale.
- Classi vere per fascia della previsione D = p0−p1: anche nella fascia più estrema "su" solo 36% corse su e 48% tocchi su; k medio 1,6–1,8 quasi costante → il modello prevede una direzione, non l'ampiezza.
- [NUOVO, il risultato chiave] La direzione è quasi perfetta quando il prossimo cambio di quota è vicino e quasi una moneta quando è lontano:
  - tick grande: prossimo cambio <5 righe AUC .976 (23% del peso), 5–19 .971 (19%), 20–99 .734 (29%), ≥100 .579 (29%);
  - stesso schema in TUTTI i regimi: t.125 .988/.955/.809/.667; t.241 .987/.967/.777/.571; t.469 .988/.971/.771/.592.
  - La differenza tra regimi è quanta parte del peso sta nelle attese lunghe (≥20 righe al prossimo cambio): tick grande 58%, t.469 28%, t.241 22%, t.125 20%. Il tick grande non è un problema diverso: ha solo molto più peso nelle attese lunghe, dove nessuno vede la direzione.
- Dove si perde la direzione (osservabile): code bilanciate (AUC .744 contro .83 se sbilanciate), quiete (età 100–499 .765; nessun cambio quota nelle ultime 200 righe .764), i1 molto attivo (>10 cambi in 50 righe: .794, 74% del peso). Lo squilibrio da solo fa .789 contro .812 del modello.
- Lieve sbilancio verso "su" (D>0 sul 55–56% del peso contro 51–54% vero), stabile V1/V2; la quota di "su" per sequenza non persiste tra metà (corr .04) → nulla da sfruttare.

## 3. Tempismo: il modello NON è in ritardo
- corr(previsione a t+d, etichetta a t) ha il massimo a d=0 in ogni regime e cala in modo simmetrico (tick grande: −1 .430, 0 .444, +1 .435).
- Regressione y_t ~ p_t + p_{t−d} (d 1/5/20, V1→V2): peso della previsione passata ±.05, guadagno fuori campione ≤0 → né lento né nervoso.
- Le corse dei tick piccoli all'inizio dell'episodio hanno accuratezza .65 (t.125) che sale a .92 dopo 20 righe: l'informazione arriva quando il prezzo si muove, non c'è ritardo da recuperare.

## 4. Tick piccoli
- Anche qui conta la direzione (oracolo: .125 +.038, .241 +.025, .469 +.015 globale) più di k (+.021/+.013/+.006).
- Varianza non spiegata: soprattutto righe lontane dal prossimo cambio (t.125 20–99 righe .599, ≥100 .398), spread 1 (.738 contro .87 con spread ≥3), corse grandi (k≥6: 6,0% della varianza totale di y non spiegata).

## 5. Quanto è recuperabile
- Tetto da rumore del modello (accordo metà 4+4 = .9985): tetto .6938 contro .6936; in ogni segmento il divario è ≤.0001 → zero da più membri.
- Recuperabile DIMOSTRATO (altre famiglie solo-train, coerente su V1 e V2): solo nelle quiete di c1 (LRU/TCN +.009 di correlazione su c1 età 100–499 ≈ +.0003 globale) e poco vicino agli eventi in c0/c2 (+.003 → +.0001). Già sfruttato in produzione (TCN/LRU nel maestro).
- Classifica (sensibilità × divario dimostrato), tutti piccoli: 1) G c1 età 100–499 ~+.00025; 2) G c1 età 20–99 ~+.00016; 3) G c2 prossimo cambio 5–19 ~+.0001; 4) G c0 prossimo cambio 5–19 ~+.0001; 5) G c0 età 100–499 ~+.00004.
- Margine teorico (oracolo di direzione) enorme ma concentrato nelle attese lunghe, dove l'informazione osservabile è minima (squilibrio AUC .57, modello .58).
