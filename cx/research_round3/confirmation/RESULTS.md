# Conferma finale: rete fine-tuned e contributo al teacher

**Il candidato combinato migliora il controllo come media di due reti, ma il vantaggio resta incerto. Il nuovo obiettivo B2P non migliora il teacher rispetto al fine-tuning ordinario equivalente.** Tutti i checkpoint finali e i pesi di miscela erano congelati prima di questa valutazione V2.

| Metodo, refit su936V1 | Media dei due parent, V2 | Blend con statico, V2 | Alpha scelto su V1-tune |
|---|---:|---:|---:|
| Statico forte | — | 0,69077717 | — |
| Head-only | 0,68948524 | 0,69098206 | 0,25 |
| Fine-tuning ordinario | 0,68938111 | **0,69138734** | 0,50 |
| B2P | 0,68961824 | 0,69128717 | 0,50 |
| B2P + ancoraggio L2-SP | **0,69002946** | 0,69118540 | 0,50 |

La colonna delle reti e quella dei blend rispondono a domande diverse: una rete migliore da sola può aggiungere meno diversità all'ensemble già esistente.

## Due endpoint dichiarati prima di V2

| Endpoint | Delta | IC95% descrittivo | IC97,5% per endpoint |
|---|---:|---|---|
| Reti combinate meno head-only | **+0,00054422** | [−0,00013843; +0,00119723] | [−0,00022750; +0,00129644] |
| Teacher B2P meno teacher con FT ordinario | **−0,00010017** | [−0,00037038; +0,00017406] | [−0,00041204; +0,00021486] |

Gli intervalli97,5% applicano una correzione Bonferroni nominale ai **due nuovi endpoint**. Non correggono l'intera ricerca storica, la variabilità dei training o l'uso passato di V2 nel progetto. Entrambi includono zero.

Altri confronti diagnostici:

- B2P blend meno statico: **+0,00051000**, IC95% [−0,00044792; +0,00142194]. Il controllo FT ordinario ottiene un incremento maggiore, **+0,00061017**, quindi quel delta sullo statico non è attribuibile al nuovo obiettivo.
- Combinato blend meno FT blend: **−0,00020193**, IC95% [−0,00070013; +0,00032079].
- B2P come coppia di reti meno FT ordinario: **+0,00023714**, IC95% [−0,00030306; +0,00080020].

Non è stato selezionato un nuovo alpha o un nuovo metodo dopo questi risultati. Questi score sono locali e non dimostrano il raggiungimento di0,675 in leaderboard.

## Come sono state separate scelta e conferma

La prima fase ha usato dodici checkpoint: sei famiglie × gli stessi due parent Train-only700/800. Il nuovo fitting usa624 sequenze V1; le altre312, con tutte le606.240 righe valutate, servono alla selezione. Per score della media dei parent vince il combinato0,69992622; il controllo più forte è head-only0,69920969. Queste scelte sono in `matched_finetune/selection_lock.json`.

Su V1, B2P otteneva però il miglior blend fra i candidati e FT ordinario il miglior blend fra i controlli. **Prima di qualsiasi nuova inferenza V2** è stata quindi dichiarata un'estensione con questo secondo endpoint, mantenendo invariato il primo. Il protocollo supplementare non è stato formulato osservando V2.

Sono stati poi rifittati su tutte936V1, a epoca3 fissa, il candidato combinato, head-only, B2P e FT ordinario. Sono invariati parent, semi, ricette e alpha scelti nella fase precedente. Nessuno score in-sample del refit è stato usato per una nuova selezione. Le copie degli otto checkpoint finali, gli hash e i due livelli di lock precedono tutti i forward V2.

Lo statico forte era stato stimato su tutta V1 nel round2. È quindi un limite comune della selezione dei blend su V1-tune, dichiarato prima del test. La nuova conferma V2 usa lo stesso statico congelato per ogni variante.

## Verifica e artefatti

V2 comprende tutte le **937 sequenze e1.759.996 righe valutate**. La metrica usa clip y/p±2, peso abs(y_clipped), Pearson globale per target e media dei due target. I3.000 bootstrap sono accoppiati per intera sequenza, con gli stessi ricampionamenti nei confronti.

Sono salvate le predizioni dei singoli membri, delle coppie e dei blend, solo alle righe valutate, con `seq`, `row_index`, SHA del checkpoint e SHA del layout. Il modello aggiorna comunque lo stato su tutte le20.000 righe e lo azzera fra sequenze. Gli alpha sono globali e condivisi dai target; nessun routing nuovo per regime è stato scelto.

File autorevoli:

- `matched_finetune/selection_lock.json`: scelta sui checkpoint train624.
- `matched_finetune/final_checkpoint_lock.json`: refit primari936 congelati.
- `extension_protocol.json`, `matched_finetune/supplemental_checkpoint_lock.json`: secondo endpoint e relativi refit congelati prima di V2.
- `matched_finetune/v2_results.json`: confronto primario.
- `matched_finetune/supplemental/v2_results.json`: tutti i confronti con FT ordinario.
- `matched_finetune/supplemental/two_endpoint_results.json`: endpoint95/97,5%.
- I corrispondenti `v2_moments.npz` permettono di ricostruire score e bootstrap senza GPU.
- `verify_artifacts.py`, `matched_finetune/verification.json`: verifica indipendente degli hash, indici, split e score delle otto predizioni con `common.wcorr_np`.

Nessun nuovo noleggio o modifica alla submission. Tutti i job di questa conferma sono terminati.
