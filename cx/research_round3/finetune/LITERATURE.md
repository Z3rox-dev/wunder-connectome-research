# Fine-tuning robusto: fonti e scelta dell'esperimento

Ricerca del 3 novembre 2026. Le evidenze qui sotto riguardano soprattutto trasferimento in visione: il loro valore per il LOB è un'ipotesi da verificare, non un risultato già trasferibile.

| Fonte primaria | Meccanismo pertinente | Rapporto con questo repository |
|---|---|---|
| Li, Grandvalet, Davoine, ICML 2018: [Explicit Inductive Bias for Transfer Learning with Convolutional Networks](https://proceedings.mlr.press/v80/li18a.html) | Regolarizzazione L2 verso i pesi iniziali preaddestrati; limita l'allontanamento dalle rappresentazioni di origine durante il trasferimento. | Non ho trovato una penalità L2-SP negli script o nel registro degli esperimenti. È l'ipotesi nuova selezionata. |
| Kumar et al., ICLR 2022: [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054) | Il riadattamento simultaneo di testa e rappresentazione può distorcere feature utili fuori distribuzione. LP-FT adatta prima la testa e poi tutti i pesi. | Il problema studiato include teste nuove; qui la testa è già addestrata sullo stesso task. Il meccanismo non si applica automaticamente. Head-only/input-only sono già stati testati: non li ripropongo come novità. |
| Wortsman et al., CVPR 2022: [Robust Fine-Tuning of Zero-Shot Models](https://arxiv.org/abs/2109.01903) | Interpolazione nello spazio dei pesi fra modello sorgente e fine-tuned per bilanciare adattamento e robustezza. | Già testato come WiSE-FT in `PLAN.md`, 27 ottobre: nei due semi il miglior estremo era il fine-tuning completo. Nessuna ripetizione identica. |

Anche SAM, EMA, SWA e soups hanno ricette/storico locali. Il SAM esistente è una variante a gradiente ritardato: il suo risultato non chiude ogni SAM esatto, ma non è l'intervento di questa prova.

## Ipotesi verificata

Il solo fine-tuning su V1 può adattarsi e contemporaneamente dimenticare parte della rappresentazione Train. Aggiungo

`L_anchor = (lambda / 2) * sum_{body parameters} ||theta - theta_source||²`

alla stessa loss e allo stesso AdamW del controllo. `head.weight` e `head.bias` possono adattarsi senza questa penalità. Il decadimento AdamW 0,01 rimane uguale in tutti i bracci: è una **variante ispirata a L2-SP con penalità aggiuntiva**, non una riproduzione esatta del paper che sostituisce la regolarizzazione verso zero.

Si provano lambda 0,01/0,1/1 contro lambda0, medesimo modello sorgente, dati, ordine dei batch, calendario ed epoche. Questa scelta rende falsificabile l'effetto dell'ancoraggio: un miglioramento sul solo modello congelato non basta, deve superare il full fine-tuning equivalente. La selezione di lambda/epoca avviene soltanto nelle 312 sequenze V1-tune, dopo training sulle altre624.

## Distinzione dal test F-step aperto nell'IDE

`test_fstep_teachers_v2.py` usa il trainer legacy con `--validonly v1`. Nel codice corrente quel valore sceglie le sequenze V1 ma assegna pesi **uniformi** alle righe; la maschera vera è usata soltanto per specifici altri valori del flag. Non attribuisco quindi a quel test una ponderazione `valid_m` che non esegue. Inoltre teacher e basi KD richiedono provenienza ricorsiva; il nome OOF da solo non basta.

Il nuovo trainer è isolato, usa direttamente la vera `valid_m` con floor0,1 e warm-up99 a peso zero, checkpoint Train-only documentato, decoder congelato e nessuna distillazione. Non modifica né avvia il test dell'utente.
