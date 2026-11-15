# Semantica del test F-step aperto nell'IDE

Il file `/workspace/cx/test_fstep_teachers_v2.py` avvia `train.py --validonly v1`. Nel trainer corrente la selezione delle sequenze usa V1, ma il ramo dei pesi nel producer assegna:

```python
VM[vi]    # validonly '', 'true', 'all'
VPM[vi]   # validonly 'pred'
ones      # altri valori, incluso 'v1'
```

Quindi **`--validonly v1` usa pesi uniformi sulle righe**, oltre al warm-up gestito dal trainer; non equivale al fine-tuning sulla maschera vera. Il valore `--validonly true` seleziona anch'esso V1 nel codice corrente e usa la maschera vera. Le due scelte rappresentano esperimenti differenti: questa osservazione non afferma che il programma attivo sia stato intenzionato a fare una delle due.

Il confronto uniform/true-mask è già stato studiato storicamente (`PLAN.md`, voci del 28–29 ottobre); non viene rivendicato come nuova scoperta algoritmica. È rilevante per interpretare il test attualmente aperto e confrontarlo con i nuovi esperimenti, che fissano esplicitamente `.1+valid_m`, con peso zero nei primi 99 passi.

Il processo del test utente e i relativi sorgenti non sono stati modificati o fermati. Questa nota non certifica la provenienza OOF dei teacher del test: quella va verificata separatamente, come nell'audit precedente.
