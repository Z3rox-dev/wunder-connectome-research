---
name: timing-quiet-machine
description: Package timing must be measured on a quiet machine, sequentially on one core, next to RT85 — parallel timings hid a +27% slowdown (RT93)
metadata:
  type: feedback
---

On 2026-11-11 I cleared RT93 (agy's WorldLOB2 + RG-LRU package) as "same time as RT85" from timings run 2-4 packages in parallel on main's cores; on the site it took 46m46s vs 36m47s (+27%). Re-timed on a quiet machine, one after the other on the same core (`taskset -c 4 python check_submission.py DIR 40`), RT93 was +14% vs RT85 (49.8 vs 43.6 us/row).

**Why:** parallel load inflates memory-bound code (the old minGRU int8 kernel) more than compute-bound code (exp/sqrt/float64 recurrences), so relative timings under contention are wrong. The site gives one vCPU and 60 min (time varies about 25%), so a wrong time estimate can mean a timeout.

**How to apply:** before recommending any package with a new kernel or architecture, check the load (`uptime`), run RT85 and the candidate in sequence on the same core with nothing else running, and scale the site time from RT85's 37 min. Treat more than +15% as a timeout risk. See [[int8-kernel]], [[period-decay-judge]].
