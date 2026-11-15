---
name: second-instance-s2
description: "how to reach and use the second idle Vast 4090 (\"s2\", label wnn-ours) for parallel training"
metadata:
  node_type: memory
  type: reference
  originSessionId: e286fa8a-4cbd-460c-96ef-38002a7b8a8c
  modified: 2026-11-10T00:15:30.079Z
---

Second Vast instance of the same account (label wnn-ours, RTX 4090, same data under /workspace/cx/data): `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988 root@ssh6.vast.ai`.

- Use the cloned environment `/workspace/cx_lit_dae_nov09_env/bin/python` (Python 3.12 / torch 2.14, same as main); the default conda python there is old (3.11 / torch 2.5).
- On 2026-11-10 main's train.py / common.py / linscan.py were synced into its /workspace/cx (previous versions kept as `*.bak_n10`); teacher files must be rsynced into its /dev/shm (29 GB free) before student runs.
- Same rules as main: at most 3 training jobs, never stop or destroy the instance. Related: [[connectome-challenge]].
