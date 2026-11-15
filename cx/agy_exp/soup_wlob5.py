"""Weight average ('soup') of WorldLOB5Net checkpoints fine-tuned from the same initial checkpoint.
Usage: soup_wlob5.py OUT.pt IN1.pt IN2.pt [...]
"""
import os
import sys
import torch


def main():
    assert len(sys.argv) >= 4, "Usage: soup_wlob5.py OUT.pt IN1.pt IN2.pt [...]"
    out_p, ins = sys.argv[1], sys.argv[2:]
    cks = [torch.load(p, map_location='cpu', weights_only=False) for p in ins]
    cfg0 = {k: v for k, v in cks[0]['cfg'].items()}
    for i, c in enumerate(cks[1:], 1):
        assert dict(c['cfg']) == cfg0, f"cfg mismatch at {ins[i]}"
    sd = {}
    max_diff = 0.0
    for k, v in cks[0]['sd'].items():
        if torch.is_floating_point(v):
            st = torch.stack([c['sd'][k].float() for c in cks], dim=0)
            sd[k] = st.mean(dim=0).to(v.dtype)
            d = float((cks[0]['sd'][k].float() - cks[1]['sd'][k].float()).abs().max())
            if d > max_diff:
                max_diff = d
        else:
            for c in cks[1:]:
                assert torch.equal(c['sd'][k], v), f"non-float mismatch {k}"
            sd[k] = v.clone()
    out_ck = dict(cks[0])
    out_ck['sd'] = sd
    tmp_p = out_p + '.tmp'
    torch.save(out_ck, tmp_p)
    os.replace(tmp_p, out_p)
    print(f"SOUP {out_p} ({len(ins)} nets) max|w0-w1|={max_diff:.5f}", flush=True)


if __name__ == '__main__':
    main()
