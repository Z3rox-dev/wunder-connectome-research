@torch.no_grad()
def predict(model, X, idx, bs=64, dev='cuda', chunk=5000, ridx=None, amp=True):
    model.eval()      # ridx: per-sequence regime index (--tick models), aligned with idx
    if ridx is None and hasattr(model, 'm1r'): ridx = _ridx(len(X))[np.asarray(idx)]
    old_tr = getattr(model, 'tick_r', None)
    out = np.zeros((len(idx), L, 2), np.float32)
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.asarray(X[idx[i:i + bs]])).to(dev).float()
        if AUG: x = augment(x)
        if LOOK[0]: x = look(x)
        if LAGHACK[0]: x = laghack(x, torch.from_numpy(np.asarray(LAGHACK[1][idx[i:i + bs]])).to(dev).clamp(-2, 2), LAGHACK[0])
        if ridx is not None: model.tick_r = torch.from_numpy(np.asarray(ridx[i:i + bs])).to(dev)
        if getattr(model, 'rcond', 0): model.reg_r = torch.from_numpy(_ridx(len(X))[np.asarray(idx[i:i + bs])]).to(dev)      # tick-class conditioning: regime index of each sequence (train or valid, by array length)
        st = None; ps = []; rs = getattr(model, 'reset', 0) or 0; ch = min(chunk, rs) if rs else chunk
        for t in range(0, L, ch):
            if rs and t % rs == 0: st = None            # periodic state reset (model trained the same way)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):
                o, st = Net.forward(model, x[:, t:t + ch], st)
            ps.append(o.float()[..., :2])
        out[i:i + bs] = torch.cat(ps, 1).cpu().numpy()
    if old_tr is not None: model.tick_r = old_tr
    return out
