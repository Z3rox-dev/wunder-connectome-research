# Fase 2 — Etichette e maschera (riassunto del fork, salvato dal principale)

1. NUOVO: i prezzi di i0 (col 0–21) sono FORMA del libro, non livello: tick grande 8–10 vettori distinti per sequenza (.469: 21, .241: 114, .125: 1448); lo stesso vettore ricompare dopo +5 tick. Anche i dp sono relativi. La direzione passata del prezzo si ricava solo dai rimescolamenti dei volumi.
2. Spread in tick decodificabile esattamente dalla forma (purezza 1,0000).
3. NUOVO: a6 = tempo dall'ultimo evento di quotazione i0; a0 = log dell'incremento di tempo della riga (a6 ≈ f(log Σ exp(3·a0)), R² .98); a5 analogo per un altro tipo di evento.
4. Etichette cambiano su ogni evento a6 e solo lì (7546/7546).
5. Tocco (P tra bid e ask): t0 = P−ask, t1 = bid−P. Corsa: vincente +k ≥ 1, perdente −(s+2j).
6. NUOVO: perdita oltre lo spread sempre pari; −(s+2) = 100% corse tick grande, 98,8% .469, 78% .241, 45% .125; mai oltre 2k.
7. Corse = 30% delle righe valutate ma 66% del peso nel tick grande (80% .469, 91–92% tick piccoli).
8. NUOVO: P è LENTO: tick grande 97,6% degli eventi coerenti con P invariato; P cambia nel 2,4% degli eventi, mediana 88 righe tra cambi (media 367).
9. f2_timeline_P.png: P fisso a +4 tick, il libro ci arriva ~1500 righe dopo e oscilla attorno al livello conteso (bid4/ask5 → (0,−1); bid5/ask6 → (−1,0); spread 2 → (−1,−1)).
10. Nessun orizzonte fisso riproduce le etichette (eventi: max 86% a 3 eventi; righe: cala oltre 100; tempo a0: solo per raffiche; zigzag ultimo livello svuotato: 35% delle corse).
11. Regola semplice migliore "P = ultimo livello svuotato": 71% delle righe (85% tocchi, 53% valutate) ma come previsione WP −.07 sul tick grande.
12. Fine sequenza: nessun zero; tick grande corse 28% nelle ultime 1000 righe contro 16% a metà (censura?), peso piccolo.
13. Maschera: dipende dalle feature (AUC .93). NUOVO tick grande: P(valutata) .139 con spread 1, .009 con spread 2; da .027 sulla riga dell'evento a .21 dopo ≥20 righe.
14. Maschera non campionata nel tempo (CV ~4); blocchi brevi (mediana 2 righe, p99 16–37), 33–47% finiscono sulla riga prima di un evento.

Punto per la previsione: nel tick grande 2/3 del peso = scommessa su dove si esaurisce una corsa (anche migliaia di righe dopo) da colonne che non mostrano il livello del prezzo; spiega il tetto ~.43.
Cautela: bid/ask assoluti ricostruiti usando le variazioni delle etichette → statistiche su P descrittive, non feature.
