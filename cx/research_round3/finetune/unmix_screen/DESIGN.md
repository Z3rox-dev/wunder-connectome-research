# Adattamento supervisionato della rappresentazione Unmix

Il codice legacy registra le quattro matrici di demixing, le pendenze della spline e le somme cumulative come buffer. Il full fine-tuning aggiorna soltanto i parametri: questi oggetti sono quindi rimasti invariati anche negli esperimenti precedenti. La revisione indipendente del registro ha trovato fitting ICA non supervisionato e readout supervisionati di feature congelate, senza un precedente adattamento del demixing tramite i target di questo modello.

La prova modifica la rappresentazione usando gli stessi624 esempi V1-fit e312 V1-select del confronto L2-SP. Sorgente LE8TM700 Train-only, seed81103 e tre epoche fisse. Il controllo già eseguito è L2-SPλ0,01, score0,6995382981. Due candidati, nessuna griglia aggiuntiva:

1. **W**: quattro matrici11×11 diventano parametri,484 gradi di libertà.
2. **W + spline monotona a precisione finita**: aggiunge320 log-perturbazioni di pendenza,80 per blocco condivise fra le11 colonne. `sl=sl0*exp(delta)` mantiene le pendenze positive; `cum=cum0+[0,cumsum(sl-sl0)]*(b-a)/K` conserva l'origine e il comportamento legacy all'inizializzazione. Gli arrotondamenti delle tabelle originali producono salti ai knot di pochi1e−6, anche negativi: non si afferma continuità o monotonia globale matematicamente esatta.

La medesima penalità L2-SPλ0,01 rimane sui vecchi parametri del corpo, con testa esclusa. Si applica anche alle nuove matrici W; sulle nuove coordinate spline si usa0,005Σdelta² in unità di log-pendenza. AdamW, OneCycle, maschera reale+.1, loss, batch, TBPTT e ordine dei dati sono quelli del controllo. La norma del gradiente considera ora anche i nuovi parametri. Medie, scale, decoder e tutti gli altri buffer rimangono fissi. Argmax/sign delle feature di evento restano non differenziabili: non è introdotto uno straight-through estimator.

Il candidato migliore avanza solo se lo score a epoca3 supera **0,6997382981**, cioè controllo+0,0002. In quel caso la stessa ricetta deve replicare sull'800 prima di una nuova conferma. Gli score delle altre epoche sono diagnostici, senza scelta dell'epoca. Nessuna V2 è letta da questo trainer. La selezione V1 e l'esplorazione storica restano limiti del test.

Il [preflight](/workspace/cx/research_round3/finetune/unmix_screen/preflight.json) verifica per entrambi: predizioni, stato e pack all'inizializzazione identici byte per byte; gradienti dei vecchi parametri identici; gradienti nuovi finiti e non nulli; export e ricaricamento di parametri perturbati con predizioni identiche. I quattro blocchi spline superano `gradcheck` in doppia precisione. La copia common eseguita è quella congelata SHA59665459; nessun file di produzione è modificato.

L'export materializza W/sl/cum negli stessi nomi e forme dei buffer originali, rimuovendo le coordinate di training delta. Il singolo modello esegue le medesime operazioni all'inferenza. **In un ensemble, buffer diversi possono impedire la condivisione delle feature tra membri**: l'assenza di nuove operazioni nel singolo modello non implica runtime complessivo invariato. Un eventuale candidato promosso richiederà verifica del pacchetto CPU e misurazione di questo costo.

Codice e protocollo sono congelati in `unmix_screen.py`, `unmix_adapt.py` e [protocol.json](/workspace/cx/research_round3/finetune/unmix_screen/protocol.json). Il protocollo include gli hash del controllo, del sorgente e degli script.
