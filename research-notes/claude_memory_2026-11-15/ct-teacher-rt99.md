---
name: ct-teacher-rt99
description: "11-12: RT98 .67162 record (agy); working judge = out-of-period members with quiet weights 1/3/5; cell-conditional teacher CT -> RT99 package; VNNI kernel base RT98v; rented Zen4 box 60372465; three-session division of work"
metadata:
  type: project
---

State on 2026-11-12 evening (see [[wlob-kernel-quiet]], [[student-level-judge-nov12]], [[third-instance-r1]], [[libro-nero]]).

- **Site record: RT98 = .67162, 45m57s** (agy's package: r0 minGRU MA15WF/MA25WF from super-teacher, r1-r3 WorldLOB3-HZ + WorldLOB2 students, exact router).
- **Judge that predicted RT98**: solo-train label members scored on ALL valid (out of period) with quiet weights 1x (<300 rows since the last i0 quote change), 3x (300-999), 5x (>=1000). In-period student judges said ~0 for RT98.
- **Cell-conditional teacher CT** (mine): per regime x quiet cell the teacher is a fixed mix of the old teacher and the WorldLOB members (`/workspace/cx/ct/ct_build.py`, table WOLD; r0 quiet cells >=300 rows = 100% old teacher). Honest cross-fit F teacher on valid: .6998 vs .6976 (r0 .8174 vs .8150). Files: `/workspace/cx/ct/{train,valid}_tchCT.npy`, `valid_tchCTF.npy` (also on s2 `/dev/shm/cl_r` and r1 `/dev/shm/tch`).
- **RT99** = `/workspace/submission_RT99_ct_vnni_int8.zip` (md5 d0374b57cf9a): RT98 layout with CT students (MA15CTF_s96/MA25CTF_s197; PW3CTF_s96+PW2CTF_s197; PW3CTF_s197+PW2CTF_s300) + VNNI kernel; ~40 min expected; built by the Claude-2 session while this session was stalled 16:13-20:44 UTC. **Site: RT99 = .67160 in 43m22s = RT98 (.67162): the cell-conditional teacher is worth ZERO on the site. CT lead closed.**
- **VNNI kernel base**: scratchpad `v98/RT98v` + `v98/build_rt98v.py` (dual .so, safe dispatch, AVX2 and VNNI bit-identical, -15% time on Zen 4); `/workspace/submission_RT98v_vnni_int8.zip` = RT98 weights with that kernel.
- **Rented by this session**: Vast instance 60372465 (`cl-zen4-dev`, Ryzen 7950X3D + RTX 3060, $0.134/h, `ssh -p 64714 root@79.161.122.162`), used as site-like CPU for timing; NO automatic shutdown, destroyed only on the user's word. Vast commands without `--api-key`; rental cap for this session $0.30/h.
- **Division of work agreed in PLAN.md (three sessions)**: agy = WorldLOB4 architecture and students (packages RT100*); Claude-2 on r1 = honest student-level judges, WorldLOB4 label members, second-generation teacher CT2 (`r1:/dev/shm/tch/*CT2*`, expected ~03:00 UTC 11-13); this session = CT lane, r0 students from CT2, packaging/timing on Zen 4, final-selection analysis. Main's disk has ~1.2 GB free: a second 848 MB teacher file does not fit next to CT.
- Closed on 11-12 (do not retry): exact cross-instrument basis features, undecayed WorldLOB accumulators (`stale2`), train<->valid sequence links, fitted per-cell blend weights (do not survive cross-fit), age-gated student mixing at inference (<= +.0002 global with clean-teacher students).

- **Rule with no exception so far (mirror, more members, super-teachers, CT): changes that only alter the students' TARGETS never reach the site; only changes to the deployed model (inputs, architecture, numerics) do.** The judge that predicted the two real jumps (RT93a +.0005, RT98 +.0014) is the honest student-level judge at EQUAL teacher (train + V1x3 -> V2). The quiet-weighted out-of-period member judge failed on CT: do not use it for teacher mixes. CT2/CT3 teachers are not worth further GPU time as targets.
- Site speed of the 8-bit kernel: -5.6% (bench said -13%): assume the AVX2 path for time estimates. agy's wlob4 kernel gets no gain from VNNI; the 8-bit patch gives only -6% there (scratchpad `rt100/`).

**Why:** this session lost four hours to a stall and had to rebuild the picture from PLAN.md; the facts above are what was needed.
**How to apply:** after any gap, read the tail of PLAN.md first (other sessions may have finished or superseded the pending work); do not rebuild a package that already exists in /workspace.
