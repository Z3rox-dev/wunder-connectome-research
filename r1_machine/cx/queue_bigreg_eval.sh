#!/bin/bash
# Main box: evaluate VABig_s96 (d256 L3, forward proxy) and VAreg_s96 (wd .05 + odrop .1) vs VA_s96 and vs the 3-small ensemble on V2. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q VABIG_DONE /workspace/cx/logs/queue_vabig.out' < /dev/null 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/VABig_s96.pt runs/ < /dev/null
python eval_mix.py VABig_s96 > logs/big_eval.log 2>&1; python paired_boot.py VA_s96 VABig_s96 > logs/big_boot.log 2>&1
python - <<'PY' >> logs/big_eval.log 2>&1
import numpy as np
zs = [np.load(f'/dev/shm/q_{n}.npz') for n in ('VA_s96', 'VA_s197', 'VAk60_s300')]
np.savez('/dev/shm/q_ENS_VA3.npz', v=np.mean([z['v'].astype(np.float32) for z in zs], 0).astype(np.float16), h=np.mean([z['h'].astype(np.float32) for z in zs], 0).astype(np.float16))
PY
python paired_boot.py ENS_VA3 VABig_s96 > logs/big_boot2.log 2>&1; python plots/regime_v2.py VA_s96 VABig_s96 ENS_VA3 > logs/big_regime.log 2>&1; echo BIGE_DONE
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q REG_DONE /workspace/cx/logs/queue_reg.out' < /dev/null 2>/dev/null; do sleep 300; done
scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/VAreg_s96.pt runs/ < /dev/null
python eval_mix.py VAreg_s96 > logs/reg_eval.log 2>&1; python paired_boot.py VA_s96 VAreg_s96 > logs/reg_boot.log 2>&1; python plots/regime_v2.py VA_s96 VAreg_s96 > logs/reg_regime.log 2>&1; echo REGE_DONE
