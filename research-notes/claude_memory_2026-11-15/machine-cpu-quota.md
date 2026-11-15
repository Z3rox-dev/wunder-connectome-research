---
name: machine-cpu-quota
description: Vast container has ~6 CPU cores of quota (not 32) and a nearly full disk; size CPU jobs accordingly
metadata:
  node_type: memory
  type: reference
  originSessionId: 2873ed23-ad53-4fc5-ba56-4bb5d0505cc6
  modified: 2026-11-08T23:56:46.180Z
---

The container's CPU quota is ~6.1 cores (`cpu.cfs_quota_us = 614400`), even though `nproc` reports 32. LightGBM with 16–32 threads ran ~15× slower than with 4. Use 1–4 threads per process and few parallel CPU jobs.

The root overlay disk (100 GB) sits at ~93–97% full (2026-11-08): check `df -h /` before writing big scratch tables, and clean session scratch afterwards.

Related: [[connectome-challenge]], [[watch-for-stalls]].
