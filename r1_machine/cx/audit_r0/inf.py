"""CPU inference of an honest r0 student on the r0 valid sequences: point preds, logits + hidden state at scored rows, front-end saturation stats."""
import os, sys, numpy as np, torch, time
os.environ["CX_QTD"] = "1"; os.environ.setdefault("TORCH_NT", "8")
sys.path.insert(0, "/workspace/cx")
import common
from common import Net
from fbm import RV, V2, V1, D, L, WARM
torch.set_num_threads(8)
name = sys.argv[1]; pth = sys.argv[2] if len(sys.argv) > 2 else f"/workspace/cx/runs_h/{name}.pt"
ck = torch.load(pth, map_location="cpu", weights_only=False)
model = Net(ck["dscale"], **ck["cfg"]); model.load_state_dict(ck["sd"]); model.eval()
X = np.load(D + "valid_x.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r")
r0 = np.flatnonzero(RV == 0)
if len(sys.argv) > 3: r0 = r0[: int(sys.argv[3])]
feat_out = {}
_ff = model.feat.forward
def ff(x, prev=None):
    o = _ff(x, prev); feat_out["f"] = o; return o
model.feat.forward = ff
BS, CH = 8, 2500
P = np.zeros((len(r0), L, 2), np.float32); LG = []; HO = []; IDX = []
# saturation accumulators over rows >= WARM
nz = np.zeros(112); sat = np.zeros(112); nrow = 0; xsat = np.zeros(112); um_sat = np.zeros(176); um_nz = np.zeros(176); dabs_q = []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(r0), BS):
        ids = r0[i:i + BS]; x = torch.from_numpy(np.asarray(X[ids]).astype(np.float32)); m = np.asarray(M[ids]).copy(); m[:, :WARM] = False
        model.feat.um.reg_r = torch.zeros(len(ids), dtype=torch.long)
        if hasattr(model, "m1r"): model.tick_r = torch.zeros(len(ids), dtype=torch.long)
        st = None
        for t in range(0, L, CH):
            o, st = model(x[:, t:t + CH], st)
            P[i:i + len(ids), t:t + CH] = o[..., :2].numpy()
            mm = torch.from_numpy(m[:, t:t + CH])
            LG.append(o[..., 2:][mm].numpy().astype(np.float32)); HO.append(model.last_o[mm].numpy().astype(np.float16)); bi_, ti_ = np.nonzero(m[:, t:t + CH]); IDX.append(np.stack([ids[bi_], ti_ + t], 1).astype(np.int32))
            f = feat_out["f"]; lo = max(WARM - t, 0)
            d = f[:, lo:, 112:224]; xr = f[:, lo:, :112]; um = f[:, lo:, 224:400]
            nz += (d != 0).sum((0, 1)).numpy(); sat += (d.abs() >= 4.999).sum((0, 1)).numpy(); xsat += (xr.abs() >= 5.19).sum((0, 1)).numpy(); nrow += d.shape[0] * d.shape[1]
            um_nz += (um != 0).sum((0, 1)).numpy()
            u4 = um.reshape(um.shape[0], um.shape[1], 4, 44)
            s_ = torch.cat([(u4[..., :11].abs() >= 7.999), (u4[..., 11:22].abs() >= 5.999), torch.zeros_like(u4[..., 22:], dtype=torch.bool)], -1).reshape(um.shape[0], um.shape[1], 176)
            um_sat += s_.sum((0, 1)).numpy()
        if i % 40 == 0: print(i, len(r0), round(time.time() - t0), flush=True)
out = "/workspace/cx/audit_r0/"
np.save(out + f"P_{name}.npy", P.astype(np.float16)); np.save(out + f"LG_{name}.npy", np.concatenate(LG)); np.save(out + f"HO_{name}.npy", np.concatenate(HO)); np.save(out + f"IDX_{name}.npy", np.concatenate(IDX))
np.savez(out + f"sat_{name}.npz", nz=nz, sat=sat, xsat=xsat, nrow=nrow, um_sat=um_sat, um_nz=um_nz, dscale=np.asarray(ck["dscale"]))
print("done", time.time() - t0)
