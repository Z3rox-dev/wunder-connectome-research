---
name: no-routine-train-valid
description: Do not train train+validation (B) versions routinely; keep validation out of student/teacher training during research
metadata:
  type: feedback
---
Keep the validation set EXCLUDED from training of students and teachers during research; select improvements with homogeneous local comparisons (official local check, eval_mix, paired bootstrap). Train+validation ("B") versions only for a few selected final candidates, and only when the user asks — never create them automatically for every generation.

**Why:** a B version cannot be validated locally, so every routine B variant would force the user to upload it to the site to evaluate it (5 submissions/day, slow). Stated explicitly by the user on 2026-10-17 after BU17 scored 0.66396 public.

**How to apply:** when a research step produces a better model, package and check the train-only (A/U) version; mention that a B version is possible but do not launch it unless requested. Related: [[connectome-challenge]].
