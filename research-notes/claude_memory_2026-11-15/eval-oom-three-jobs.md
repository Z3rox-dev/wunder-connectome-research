---
name: eval-oom-three-jobs
description: 3 concurrent train.py jobs on the 24 GB GPU die with CUDA OOM at their eval; set CX_EVAL_BS=16
metadata:
  node_type: memory
  type: feedback
  originSessionId: e286fa8a-4cbd-460c-96ef-38002a7b8a8c
  modified: 2026-11-10T00:15:26.186Z
---

With 3 `train.py` jobs on the 24 GB GPU, the in-training evaluation (bs 64 x chunk 5000) peaks at ~8 GB per job and PyTorch keeps it reserved, so the third job to evaluate dies with CUDA OOM (seen 2026-11-10 on main, three times). Any extra GPU script running at that moment makes it worse.

**Why:** lost ~1 hour of runs on 11-10 before finding it.

**How to apply:** export `CX_EVAL_BS=16` for every job (train.py `evaluate` reads it and empties the cache; the 11-10 job scripts job_xpath.sh / job_tdkd.sh / job_tdc.sh already do). For jobs already running with the old code, stagger their evals with SIGSTOP/SIGCONT. Avoid running GPU diagnostics while three trainings approach an eval. A separate sporadic "CUDA illegal memory access" crash also exists in graph mode; just rerun. Related: [[machine-cpu-quota]], [[watch-for-stalls]].

**Update 2026-11-10 (my reading, 3 cases):** the sporadic "CUDA illegal memory access" crashes of graph-mode trainings (LQA_s300, QDW_s96, QP_s400) happened while I was running separate GPU scripts on the same machine (smoke tests, evaluations). Do not run any other GPU process on a machine while graph-mode trainings are running: use the other machine or the CPU, or wait. Also: check `nvidia-smi` memory after every launch (3 jobs = ~4.7 GB; 9.4 GB meant 6 jobs on s2 and I missed it), and after a remote kill verify with `ps` that the processes are gone before relaunching.

**Update 2026-11-10 evening (2 more cases, no other GPU process running):** QDWM_s197 died at start and QDFM12_s300 a few minutes in, both with "CUDA illegal memory access" (`cuMemcpyHtoDAsync`), each being one of three jobs launched 45 s apart on main; the other two jobs survived and an immediate relaunch worked. So the crash also happens on its own right after a staggered launch. **How to apply:** after every launch of 3 jobs re-check a few minutes later that all 3 are alive (a job with an empty progress line has crashed); chains that wait for `_DONE` markers must tolerate a relaunch (remove the `_FAIL` line before the chain reads it, or make the chain retry once).

**Update 2026-11-11 (my mistake):** I put a remote launch (`setsid nohup ./chain.sh &`) inside a retry loop whose ssh call timed out before printing its success marker; the loop relaunched it and three copies of the chain were running on s2 (two were waiting to start the same jobs again). **How to apply:** launch a remote chain exactly once in its own short ssh command, then verify with a separate command (`ps -eo pid,ppid,args | grep "[.]/chain"`: one process with PPID 1); never combine a launch with a long `sleep` or with a retry loop.
