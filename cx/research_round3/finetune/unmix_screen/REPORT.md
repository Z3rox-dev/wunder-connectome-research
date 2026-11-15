# Demixing supervisionato: screen concluso senza avanzamento

**L'adattamento supervisionato delle matrici Unmix e della spline non supera la soglia fissata prima della prova.** I parametri si aggiornano realmente, ma il miglior incremento V1 è appena0,00002756 rispetto al controllo equivalente. Non viene avviata una replica sull'800 e non viene letta V2 per questo screen.

| Metodo, epoca3 fissa | Nuovi parametri | V1-select | Δ sul controllo L2-SP |
|---|---:|---:|---:|
| L2-SP0,01, Unmix congelato | 0 | 0,6995382981 | — |
| L2-SP0,01 + W trainabile | 484 | 0,6995423325 | +0,0000040344 |
| L2-SP0,01 + W e spline trainabili | 804 | 0,6995658588 | +0,0000275607 |

La regola predefinita richiedeva **score >0,6997382981**, cioè almeno0,0002 oltre il controllo. È rimasta invariata dopo i risultati. Non è stata scelta un'altra epoca o una penalità più favorevole. Il risultato chiude questa ricetta circoscritta, senza dimostrare che ogni possibile apprendimento del demixing sia inutile.

La novità rispetto agli esperimenti locali è verificata: W/sl/cum erano buffer, esclusi da `named_parameters()` e quindi anche dal precedente full fine-tuning. Le prove storiche trovate riguardavano ICA non supervisionata, aggiunta di Unmix congelato e readout delle sue feature. Qui il gradiente dei target attraversa per la prima volta il demixing nella rete. [Disegno e protocollo](/workspace/cx/research_round3/finetune/unmix_screen/DESIGN.md) descrivono la parametrizzazione e le differenze esatte dal controllo.

Training su624 sequenze V1-fit, selezione su312 V1-select; sorgente Train-only LE8TM700, seed81103, tre epoche. Stessi dati, maschera, loss, ottimizzatore e schedule del controllo già eseguito. L'ancoraggio dei vecchi parametri è rimasto identico. La norma del gradiente include i nuovi parametri, come dichiarato. Nessuna distillazione e nessun nuovo noleggio.

I controlli prima dell'addestramento mostrano inizializzazione e pack identici byte per byte, gradienti precedenti identici e gradienti nuovi non nulli. Una review indipendente non ha trovato bug bloccanti. La [verifica finale CPU](/workspace/cx/research_round3/finetune/unmix_screen/verification.json) conferma punteggi dai momenti, pesi W effettivamente cambiati, buffer rimanenti identici, schema del checkpoint invariato e ricaricamento nel Net standard. Le pendenze sono positive; i minuscoli salti ai knot dovuti alla precisione finita sono ereditati dalla rappresentazione legacy, quindi non si afferma monotonia globale matematicamente esatta.

L'export mantiene le stesse operazioni nel singolo modello; matrici diverse fra membri potrebbero però impedire la condivisione delle feature in un ensemble. Non viene avanzata una garanzia di costo CPU complessivo invariato.

I due job hanno richiesto rispettivamente97,0 e125,9 secondi di tempo osservato, con picco tensoriale PyTorch338 e347MB. Entrambi sono terminati. I risultati e gli hash dei checkpoint sono in [w/result.json](/workspace/cx/research_round3/finetune/unmix_screen/w/result.json), [w_spline/result.json](/workspace/cx/research_round3/finetune/unmix_screen/w_spline/result.json); la decisione è congelata in [selection.json](/workspace/cx/research_round3/finetune/unmix_screen/selection.json).
