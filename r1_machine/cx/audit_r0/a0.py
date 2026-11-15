import torch, numpy as np, sys, glob, os
torch.set_num_threads(4)
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for f in sorted(glob.glob("/workspace/cx/runs_h/*.pt")) + sorted(glob.glob("/workspace/cx/runs/MA*CT*.pt")) + sorted(glob.glob("/workspace/cx/runs/MA*WF*.pt")) + sorted(glob.glob("/workspace/cx/runs/MA*SV*.pt")):
    try:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        c = ck.get("cfg", {})
        print(os.path.basename(f), "cell", c.get("cell"), "dist", c.get("dist"), "tick", c.get("tick"), "qtd", c.get("qtd"), "sside", c.get("sside"), "hier", c.get("hier"), "sx", c.get("sx"), "m1r" in ck["sd"], "hist", (ck["hist"][-1].get("v2"), ck["hist"][-1].get("v1")) if ck.get("hist") else None)
    except Exception as e: print(os.path.basename(f), "ERR", str(e)[:100])
