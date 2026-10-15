import re, json, glob, os
def parse(p):
    L, E, args, done = [], [], '', None
    for s in open(p, errors='ignore'):
        m = re.match(r'b (\d+)/(\d+) loss ([\d.]+) lr ([\d.e+-]+) t (\d+)s', s)
        if m: L.append((int(m[1]), int(m[2]), float(m[3]), float(m[4]), int(m[5]))); continue
        if s.startswith('EVAL '):
            try: E.append(json.loads(s[5:]))
            except Exception: pass
        elif s.startswith('Namespace('): args = s
        elif s.startswith('DONE'): done = s.strip()
    return dict(name=os.path.basename(p)[:-4], loss=L, ev=E, args=args, done=done)
def allruns(d='/workspace/cx/logs'):
    return [r for r in (parse(p) for p in sorted(glob.glob(d + '/*.log'))) if r['loss']]
if __name__ == '__main__':
    for r in allruns():
        a = r['args']; g = lambda k: (re.search(k + r"=('?[^,)]*)", a) or [0, '?'])[1]
        e = r['ev']
        print(f"{r['name']:16s} cell={g('cell'):22s} hid={g('hid'):4s} L={g('layers'):2s} ep={g('epochs'):4s} kd={g('kd'):5s} addv={g('addvalid'):8s} nb={r['loss'][-1][1]:5d} nev={len(e):3d} v1={max([x.get('v1',0) for x in e], default=0):.4f} v2last={(e[-1].get('v2',0) if e else 0):.4f} {'done' if r['done'] else 'RUN/STOP'}")
