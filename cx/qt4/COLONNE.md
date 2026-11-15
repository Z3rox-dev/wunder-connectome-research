# Ricostruzione delle 112 colonne: stato al 10-11, 17:45 GMT+2

Le ricostruzioni vengono da due sessioni che hanno lavorato in parallelo:
- **workspace-65**: volumi, audit, extra;
- **workspace-73**: prezzi, trade.

Tutte le verifiche sono fatte su `valid.parquet` in float32, su sequenze non usate per il fit.

## Schema generale

Ogni blocco è generato così:

1. si parte da **quantità intere** (lotti, mezzi tick, microsecondi, conteggi);
2. le si **ruota con una matrice ortonormale**, una per blocco e per lato, comune a i0 e i1;
3. si applica un **QuantileTransformer di sklearn** con 100 quantili, uno per regime e per blocco, e poi Φ⁻¹. Il risultato è tagliato a ±5,199.

Conseguenze dello schema:
- Il valore grezzo è lineare a tratti in p = Φ(z)·99, con nodi agli interi 0…99.
- Il sotto-campione di sklearn è di 10.000 valori, quindi le posizioni dei quantili sono 101·k: **i nodi sono valori realmente osservati** (interi).
- Più valori uguali formano un atomo nel punto medio dei nodi coincidenti.
- **Limite fisico**: il quantile p/99 è arrotondato in float32. Nelle code molto larghe, e per Δt oltre circa 2,7e4, gli interi non si possono più risolvere esattamente.

## Colonne per gruppo

| Colonne | Gruppo | Generazione | Stato | File |
|---|---|---|---|---|
| 0–10, 11–21, 52–62, 63–73 | prezzi bid/ask i0, i1 | per lato: 1 eco del mid + 10 distanze dei livelli dal mid in mezzi tick, in ordine di rango | **esatti**: r0 99,98%, r1–r3 100% | `runs/qpx_v2.pt` (ws-73) |
| 22–32, 33–43, 74–84, 85–95 | volumi bid/ask i0, i1 | per lato: 1 eco + 10 volumi di livello in lotti, con segno fisso; n = (G_r(p) + c0_r) @ A_lato | **esatti**: corpo 100% in tutti i regimi; code esatte su r3 e, con l'aggancio agli interi, in r0/r1/r2 per le righe con ≤ 3 colonne in coda (100%); righe con ≥ 4 colonne in coda (0,2–5%) esatte solo in parte | `runs/qtd_v4.pt` + `qt4/snapdec.py` (ws-65) |
| 44–47, 96–99 | prezzo dei trade (dp) | 4 sorgenti in mezzi tick (a, Δa, b, Δb): a = prezzo dello scambio (o ask) − mid, b idem con il bid; Δ = differenza con la riga prima | **esatti** | `runs/qdp.pt` (ws-73) |
| 48–51, 100–103 | volume dei trade (dv) | (X1, X1(t−1)−X1, X2, X2(t−1)−X2) in lotti; X1 = acquisti (lato ask), X2 = vendite (lato bid); rotazione 4×4 comune | **esatti** | `qt3/trade_decode.pt` (ws-73) |
| 104 | a0 | QT_r(log Δt), Δt intero (probabilmente µs), nodi = log di interi | **esatto** fino a Δt ≈ 2,7e4 (51–65% delle righe); oltre, errore relativo ~1e-5 | `qt4/dt_map_r*.npz` |
| 105 | a1 | QT_r(log(Δt_t / Δt_{t−1})) | **formula esatta** (coppie con lo stesso rapporto danno lo stesso valore); nodi non ancora estratti | — |
| 106 | a2 | media mobile esponenziale **veloce** di Δt (probabilmente sul log): a2_t = f(a2_{t−1}, Δt_t) | struttura certa (determinismo 100%); costante λ aperta | — |
| 107 | a3 | media mobile esponenziale **lenta** di Δt: a3_t = f(a3_{t−1}, Δt_t) | struttura certa; λ aperta | — |
| 108 | a4 | f(Δt_t, a2_{t−1}): Δt della riga rispetto alla media veloce | struttura certa | — |
| 109 | a5 | tempo dall'ultimo **trade di i0** (entrambi i lati; atomo −5,199 = 0); dopo l'azzeramento è funzione monotona esatta di a0 | struttura certa; 3–15% di azzeramenti ancora da spiegare | — |
| 110 | a6 | tempo dall'ultimo **cambio di quota di i0** (stessa forma di a5) | struttura certa | — |
| 111 | a7 | numero di righe precedenti con timestamp negli ultimi ~1000 unità di tempo (1 ms se l'unità è il µs) | **99,7%** esatto (il resto è compatibile con timestamp a risoluzione più fine) | — |

Tutti gli extra sono **invarianti allo scambio bid/ask**.

## Volumi: dettagli (ws-65)

### Unità del lotto e costante c0

| Regime | Unità del lotto, nella scala di `qtd.pt` | c0 (lotti, scalare unico) |
|---|---|---|
| r0 | 1,21875 | −1.681.327,045 |
| r1 | 0,41962 | −799.627,755 |
| r2 | 0,021194 | −229.294,183 |
| r3 | 0,13767 | −22.929,666 |

I valori di c0 sono quelli di `qtd_v4.pt`, con le code rifittate; in `qtd_v3.pt` valgono −1.682.075,114 / −8.723,393 / −230.433,731 / −22.929,666. Il c0 soddisfa 21 vincoli su 21 con errore ≤ 3e-4.

### Ranghi e segni

| Lato | Sorgenti in ordine di rango (1 = miglior livello … 10) | Segni delle sorgenti 0..10 |
|---|---|---|
| Bid | 1, 2, 9, 4, 8, 3, 6, 7, 5, 10 | 0, −, +, +, −, +, +, −, −, +, − |
| Ask | 1, 2, 4, 8, 6, 5, 9, 3, 7, 10 | 0, −, +, −, −, +, −, +, −, +, + |

La sorgente 0 è l'eco su entrambi i lati.

### Integrità su sequenze nuove

Quota di incrementi e livelli interi entro 0,02 lotti:

| Regime | Corpo | Code |
|---|---|---|
| r0 | 100% | 100% con ≤ 3 colonne in coda; 6–74% con ≥ 4 (0,4–0,6% delle righe) |
| r1 | 100% | 100% con ≤ 3 colonne in coda; 6–74% con ≥ 4 (2,7–5,3% delle righe) |
| r2 | 100% | 100% con ≤ 3 colonne in coda; 57–100% con ≥ 4 (0,2–4,5% delle righe) |
| r3 | 100% | 100% |

La coda bassa di r1 vale **794.428 lotti**, non 3.524 come in tutte le versioni precedenti (compresa la produzione RT85): il 12–14% delle righe di r1 i0 era decodificato male.

## Punti aperti

- Costanti λ di a2/a3 e forma esatta (log o lineare) di a2, a3, a4, a5, a6, con i relativi nodi.
- Gli azzeramenti di a5 non spiegati.
- Nodi alti di a0 oltre il limite del float32 (si possono solo stimare).

## Script principali (cx/qt4/)

- Audit dei volumi: `aud1`–`aud6.py`
- Rifit dei volumi: `vrefit.py`, `vr_lib.py`, `build_qtd_v2.py`
- Costante c0: `c0search.py`
- Volumi assoluti e ranghi: `absvol.py`, `ranks.py`, `twins.py`, `shift.py`, `chains.py`
- Δt e a0: `dtsolve4.py`
- Extra: `ex0`–`ex11.py`, `a7win*.py`
