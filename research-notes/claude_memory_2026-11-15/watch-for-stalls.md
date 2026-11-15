---
name: watch-for-stalls
description: "Long queues need a watchdog that wakes on stall/death, not only on the DONE marker"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 80f324e4-964b-4f96-9c62-5dab9afffa50
  modified: 2026-10-31T10:30:03.052Z
---

When waiting on a long pipeline, never rely only on a "wait for DONE marker" waiter: also wake up if the queue PID dies or no log changes for ~25 min, and check the GPU isn't idle.

**Why:** 2026-10-31 queue_rt65b sat blocked ~3 h (main GPU idle) because its `while ps aux | grep -q "[L]E8TCNAV1_s"` matched its own launching command line (the heredoc text). The user was unhappy: "devi monitorare periodicamente… se no rischi di rimanere in attesa per sempre".

**How to apply:** launch queues from a clean command (write the script first, then `setsid nohup ./x.sh` in a separate call); wait loops must not grep for strings that appear in the launcher; pair every waiter with a stall/death check.
