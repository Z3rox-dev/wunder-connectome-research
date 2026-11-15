#!/bin/bash
# Build RT11 (B = LXV1 x4: HP07 with valid repeated once) and RT12 (B = LXT x4: HP07 train-only) once the support boxes finish; A = BV3GF_T12H_s96/s197.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
fetch() { # fetch PORT HOST NAME
  until ssh -o ConnectTimeout=15 -p $1 root@$2 "test -f /workspace/cx/runs/$3_last.pt && grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 120; done
  scp -q -P $1 root@$2:/workspace/cx/runs/$3_last.pt runs/ < /dev/null
}
fetch 7774 142.115.153.129 LXV1_s96; fetch 7774 142.115.153.129 LXV1_s197; fetch 15893 183.88.235.132 LXV1_s300; fetch 15893 183.88.235.132 LXV1_s400
python make_csub6.py sub/RT11 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXV1_s96_last.pt runs/LXV1_s197_last.pt runs/LXV1_s300_last.pt runs/LXV1_s400_last.pt > logs/rt11_build.log 2>&1
ref311/bin/python check_submission.py sub/RT11 300 > logs/check_RT11_300.log 2>&1
cp sub/RT11.zip /workspace/submission_RT11_routed_A2gen2_B4hp07vrep1.zip; echo RT11_DONE >> logs/queue_build1112.out
for s in 96 197 300 400; do fetch 35768 154.68.174.226 LXT_s$s; done
python make_csub6.py sub/RT12 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXT_s96_last.pt runs/LXT_s197_last.pt runs/LXT_s300_last.pt runs/LXT_s400_last.pt > logs/rt12_build.log 2>&1
ref311/bin/python check_submission.py sub/RT12 300 > logs/check_RT12_300.log 2>&1
cp sub/RT12.zip /workspace/submission_RT12_routed_A2gen2_B4hp07trainonly.zip; echo RT12_DONE >> logs/queue_build1112.out
