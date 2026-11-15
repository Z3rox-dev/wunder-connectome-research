---
name: times-gmt-plus-2
description: User wants every time/ETA reported in GMT+2 (not UTC)
metadata:
  node_type: memory
  type: feedback
  originSessionId: 80f324e4-964b-4f96-9c62-5dab9afffa50
  modified: 2026-10-22T22:34:11.884Z
---

Report all clock times and ETAs to the user in GMT+2 (UTC + 2 h), e.g. "verso le 01:30 (GMT+2)". Logs, PLAN.md and memory entries may stay in UTC, but convert before writing to the user.

**Why:** the user asked explicitly on 2026-10-22 ("gli orari mi servono gmt + 2"); UTC times forced them to convert.

**How to apply:** whenever a reply mentions a time (results ETA, reboot time, contract end), add 2 h to the UTC value and label it GMT+2. Related: [[connectome-challenge]].
