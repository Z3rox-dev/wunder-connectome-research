"""Joint random search around the label-member recipe (LE8T, train-only). Writes rs/configs.txt: 'TAG|FLAGS' per line. Trial 0 = baseline anchor."""
import numpy as np, sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40; r = np.random.RandomState(2026)
space = dict(lr=[5e-4, 7e-4, 1e-3, 1.4e-3, 2e-3], wd=[0.003, 0.01, 0.03, 0.1], epochs=[6, 8, 10], H=[160, 192, 224, 256], sside=[32, 48, 64],
             hier=[96, 128, 160], mse=[0.0, 0.05, 0.1, 0.2], maskfloor=[0.03, 0.1, 0.3], nb=[15, 25, 33], bs=[12, 16, 24], b2=[0.99, 0.999], dclip=[3.0, 5.0, 8.0])
base = dict(lr=1e-3, wd=0.01, epochs=8, H=192, sside=48, hier=128, mse=0.1, maskfloor=0.1, nb=15, bs=16, b2=0.999, dclip=5.0)
def flags(c): return (f"--lr {c['lr']} --wd {c['wd']} --epochs {c['epochs']} --cell mingru-H{c['H']} --hid {c['H']} --sside {c['sside']} --hier {c['hier']} "
                      f"--mse {c['mse']} --maskfloor {c['maskfloor']} --nb {c['nb']} --bs {c['bs']} --b2 {c['b2']} --dclip {c['dclip']}")
with open('/workspace/cx/rs/configs.txt', 'w') as f:
    f.write(f"RS00|{flags(base)}\n")
    for i in range(1, N):
        c = {k: v[r.randint(len(v))] for k, v in space.items()}
        f.write(f"RS{i:02d}|{flags(c)}\n")
print(open('/workspace/cx/rs/configs.txt').read())
