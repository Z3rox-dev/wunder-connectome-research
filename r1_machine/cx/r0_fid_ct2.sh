#!/bin/bash
cd /workspace/cx; PY=/venv/main/bin/python
until grep -q "^DONE" logs/MA25CT2F_s197.log 2>/dev/null; do sleep 30; done
NT=12 REGS=0 CX_QTD=1 $PY infer_cpu_r0.py MA15CT2F_s96=runs/MA15CT2F_s96.pt MA25CT2F_s197=runs/MA25CT2F_s197.pt > logs/r0_fid_ct2.log 2>&1
$PY fid.py 0 /dev/shm/tch/valid_tchCT2F.npy MA15CT2F_s96 MA25CT2F_s197 MA15CTF_s96 MA25CTF_s197 >> logs/r0_fid_ct2.log 2>&1
$PY fid.py 0 /dev/shm/tch/valid_tchCTF.npy MA15CT2F_s96 MA25CT2F_s197 MA15CTF_s96 MA25CTF_s197 >> logs/r0_fid_ct2.log 2>&1
echo R0_FID_DONE >> logs/r0_fid_ct2.log
