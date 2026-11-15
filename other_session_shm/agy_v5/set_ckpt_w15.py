"""Stamp exact per-regime w15 readout weights into a WorldLOB5Net checkpoint without mutating the source file."""
import os
import sys
import torch


def main():
    assert len(sys.argv) == 4, 'Usage: set_ckpt_w15.py IN.pt OUT.pt w0,w1,w2,w3'
    in_p, out_p, w_s = sys.argv[1], sys.argv[2], sys.argv[3]
    ws = [float(x) for x in w_s.split(',')]
    assert len(ws) == 4, ws
    ck = torch.load(in_p, map_location='cpu', weights_only=False)
    ck['sd'] = dict(ck['sd'])
    ck['sd']['w15'] = torch.tensor(ws, dtype=torch.float32)
    tmp_p = out_p + '.tmp'
    torch.save(ck, tmp_p)
    os.replace(tmp_p, out_p)
    print(f'SET_W15 {out_p} -> {ws}', flush=True)


if __name__ == '__main__':
    main()
