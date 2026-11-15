#!/bin/bash
# Main box: second routed package RT2 = set A from the public record BV3GF (gen-2 recency targets; BV3GF_T12H_s96/s197 fine-tuned) + set B = LX x4. Built right after RT1. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q RT1_DONE logs/queue_rt1.out 2>/dev/null; do sleep 120; done
python make_csub6.py sub/RT2_A2_B4 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LX_s96_last.pt runs/LX_s197_last.pt runs/LX_s300_last.pt runs/LX_s400_last.pt > logs/rt2_build.log 2>&1
ref311/bin/python check_submission.py sub/RT2_A2_B4 300 > logs/check_RT2_300.log 2>&1
cp sub/RT2_A2_B4.zip /workspace/submission_RT2_routed_A2gen2_B4longmemory.zip; echo RT2_DONE
