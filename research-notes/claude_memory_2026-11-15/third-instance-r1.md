---
name: third-instance-r1
description: "r1" = Vast RTX 4090 rented 2026-11-12 by the Fable session (label cl-fable-r1, instance 60376811) for its own experiments; how to reach it, what is on it, transfer tricks
metadata:
  type: reference
---

Third Vast box "r1" (label `cl-fable-r1`, instance id 60376811, RTX 4090, 24 cores, 125 GB RAM, 85 GB disk, 31 GB /dev/shm, $0.397/h), rented 2026-11-12 16:10 UTC by the Fable session on the user's instruction ("se hai bisogno di box affittale su vast max spesa 0.40"; the hourly TOTAL incl. disk must stay <= $0.40: a 170 GB disk made it $0.42, so 85 GB).

- Reach: `ssh -o BatchMode=yes -p 39559 root@154.68.174.226` (direct). Keys of main and s2 were attached with `vastai attach ssh 60376811 "<pubkey>"` (appending to authorized_keys by hand does NOT work on Vast).
- Python: `/venv/main/bin/python` (torch 2.14.1+cu130); pyarrow, scipy, scikit-learn, pandas, matplotlib were missing in the image and installed with `uv pip install`.
- Data: `/workspace/cx/data/{train,valid}_{x,y,seq}.npy`, `valid_m.npy` rebuilt on the box from the official zip (`aria2c -x16` from files.wundernn.io, ~5 min) and verified identical to main (hash of sampled sequences + sequence order). Code + tables + small data files rsynced from main; honest students in `/workspace/cx/runs_h/`; honest teacher TQU in `/dev/shm/tch/`; predictions in `/dev/shm/pred/`.
- Network trap: single ssh/rsync streams from main or s2 to r1 run at 0.2-4 MB/s. Use byte-range parallel streams: `scratchpad r1/ppush.sh SRC DEST N` (from main) and `scratchpad r1/relay.sh SRC_ON_S2 DEST_ON_R1 N` (s2 -> pipe through main -> r1, md5-checked; 850 MB in ~1.5 min with 20 streams). main's disk is full: never stage big files on main.
- Launch pattern that returns: `ssh r1 'cd /workspace/cx && (setsid nohup ./x.sh > /dev/null 2>&1 < /dev/null &); sleep 2; ps ...'`, then verify in a separate command (see [[eval-oom-three-jobs]], [[watch-for-stalls]]).
- My helper scripts on r1: `infer_valid.py` (predictions on all valid), `fbeval.py` (cell tables: regime x rows-since-quote-change, c0/c1/c2), `an1.py`, `an2.py`, `agy_exp/train_wlob3_fb.py` (= agy's trainer + env `WL_QW=300:3,1000:5` quiet-cell loss weights).
- Rules: same as the other boxes (max 3 trainings, never stop/destroy without the user's word; it is billed until destroyed, so remind the user when the work on it is over). Related: [[second-instance-s2]], [[connectome-challenge]].
