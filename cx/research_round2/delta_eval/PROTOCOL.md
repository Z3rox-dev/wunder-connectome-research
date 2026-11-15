# DeltaNet: confronto di diversità sul teacher

Protocollo fissato prima di nuove valutazioni V2. Tre bracci confermativi: minGRU-H192, minGRU-H256 a capacità comparabile e GatedDeltaNet allenati da zero sugli stessi4096 esempi train, seed71103, quattro epoche; backbone scelti dal rispettivo best su192 sequenze V1. Non si ricostruisce DeltaNet dal campo `cfg` (che resta minGRU): si usa `delta_model.build(kind,dscale,seed)`, poi `load_state_dict`.

1. Attendere la fine di tutte e tre le corse: quattro epoche in history e nessun processo train corrispondente. Controllare SHA del costruttore custom.
2. Copiare i best in checkpoint congelati sotto questa cartella; registrare SHA256 e manifest.
3. Inferenza su **tutta V1**, stato azzerato per ogni sequenza. Salvataggio solo delle righe valutate, ma elaborazione causale di tutte le20000 righe.
4. Baseline forte: readout statico per regime, allenato su V1, che combina sei previsioni di minGRU×8/LRU×3/TCN×1; stessi pesi del precedente esperimento, senza gate condizionato.
5. Per ciascun nuovo backbone scegliere su V1 il migliore blend con alpha∈{0;0,025;0,05;0,1;0,2;0,3;0,5}, applicato globalmente oppure solo a r3. Stessa griglia per DeltaNet e i due minGRU. Alpha condiviso fra i target. Identità inclusa, favorita in caso di parità. Nessun ritaglio per target a posteriori.
6. Scrivere selection_lock con pesi e SHA **prima di V2**.
7. V2 richiede flag esplicito e lock già presente; applicare configurazioni congelate senza altre scelte. Confronti: DeltaBlend−statico, minGRUBlend−statico, DeltaBlend−minGRU-H192Blend e DeltaBlend−minGRU-H256Blend. Riportare anche singoli, target e regimi come descrizioni.
8. Pearson globale ufficiale locale, clip y/p±2, w=abs(y_clipped), maschera vera dopo warm-up; bootstrap3000 per intera sequenza, appaiato e condizionato alle scelteV1.

I cache baseline sono float16, i nuovi output salvati float32. V1/V2 sono split casuali per sequenza; V2 è esclusa dal fit corrente ma riutilizzata storicamente. Lo statico usa V1 anche per stimare i pesi: il suo punteggioV1 e i confronti di selezione non sono evidenza fuori campione.

L'evaluator usa batch4, chunk1000, allocator PyTorch CUDA limitato a2,25GiB, lasciando margine per contesto CUDA e librerie entro il limite operativo di3GiB. Nessun noleggio.

```bash
python evaluate_delta_blends.py --phase prepare-v1
python evaluate_delta_blends.py --phase v1 --nseq 4096 --seed 71103 --epochs 4
python evaluate_delta_blends.py --phase v2 --allow-v2
```

`prepare-v1` usa soltanto CPU. La seconda chiamata parte solo a training terminato; la terza rifiuta di funzionare senza lock o con hash cambiati.

Il controllo H256 è stato aggiunto prima di qualsiasi nuova valutazioneV2 per separare la famiglia architetturale dalla maggiore capacità. Usa `capacity_model.build(kind,dscale,seed)` e lo stesso front-end/head d192; il suo SHA viene controllato separatamente.
