w = 0.5 * (np.abs(np.clip(Y[:, 0], -2, 2)) + np.abs(np.clip(Y[:, 1], -2, 2)))
d = np.sign(col('nb') + col('na')); pm = P[:, 0] - P[:, 1]; la = np.log1p(col('age'))
def g(*n): return np.stack([col(c) for c in n], 1)
q = g('qb', 'qa', 'qimb', 'dqb_s', 'dqa_s', 'velb', 'vela', 'accb', 'acca', 'dqb16', 'dqa16', 'dqb64', 'dqa64', 'qb_ev', 'qa_ev')
fl = g('addb', 'adda', 'canb', 'cana', 'trb', 'tra', 'ntr_s', 'ntr64'); fl = np.c_[fl, fl[:, 0] - fl[:, 1], fl[:, 2] - fl[:, 3], fl[:, 4] - fl[:, 5],
                                                                           (fl[:, 2] + fl[:, 4]) / (col('age') + 1), (fl[:, 3] + fl[:, 5]) / (col('age') + 1)]
tr = g(*[f'dps{i}' for i in range(4)], *[f'dvs{i}' for i in range(4)], *[f'dp64_{i}' for i in range(4)])
i1 = g('i1n_s', 'i1m_s', 'i1m500', 'i1imb', 'di1imb_s')
last = g('lb', 'la', 'prevwait', 'ltr', 'mom3', 'mom10', 'mom30', 'nev1000')
tm = g('a0', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'sp')
GR = {'none': np.zeros((len(R), 0)), 'queues': q, 'flow-decomp': fl, 'trades dp/dv': tr, 'i1 in wait': i1, 'last-change cfg': last, 'timers': tm}
GR['all'] = np.concatenate([GR[k] for k in ('queues', 'flow-decomp', 'trades dp/dv', 'i1 in wait', 'last-change cfg', 'timers')], 1)
