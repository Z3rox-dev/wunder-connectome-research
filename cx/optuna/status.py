import optuna
s = optuna.load_study(study_name='gru_kd', storage='sqlite:////workspace/cx/optuna/study.db')
d = [t for t in s.trials if t.state.name == 'COMPLETE']; print(f'{len(d)} completati, {sum(t.state.name == "RUNNING" for t in s.trials)} in corso')
for t in sorted(d, key=lambda t: -t.value)[:10] + [t for t in d if t.number == 0]:
    print(f'#{t.number:3d} V1 {t.value:.4f} V2 {t.user_attrs.get("v2", 0):.4f} ' + ' '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in t.params.items()))
