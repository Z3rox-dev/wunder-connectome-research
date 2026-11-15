#!/bin/bash
set -e
cd /workspace/cx

echo "=== Waiting for PARF2TK40X_MS_s300_last.pt and QBRF2TK40X_MS_s197_last.pt on s2 ==="
while true; do
    status=$(ssh -o StrictHostKeyChecking=no -p 7774 root@142.115.153.129 '
        if [ -f /workspace/cx/runs/PARF2TK40X_MS_s300_last.pt ] && [ -f /workspace/cx/runs/QBRF2TK40X_MS_s197_last.pt ]; then
            if ! ps aux | grep -Eq "[P]ARF2TK40X_MS_s300|[Q]BRF2TK40X_MS_s197|[P]ATK40X_MS_s300|[Q]BTK40X_MS_s197"; then
                echo "READY"
            else
                echo "FINISHING"
            fi
        else
            l1=$(tail -n 1 /workspace/cx/runs/patk40x_ms_s300.log 2>/dev/null)
            l2=$(tail -n 1 /workspace/cx/runs/qbtk40x_ms_s197.log 2>/dev/null)
            echo "RUNNING | L1: $l1 | L2: $l2"
        fi
    ')
    echo "[$(date -u +%H:%M:%S)] $status"
    if [ "$status" = "READY" ]; then
        break
    fi
    sleep 20
done

echo "=== Copying checkpoints from s2 to main ==="
ssh -o StrictHostKeyChecking=no -p 7774 root@142.115.153.129 "tar -cf - -C /workspace/cx/runs PATK40X_MS_s300_last.pt PARF2TK40X_MS_s300_last.pt QBTK40X_MS_s197_last.pt QBRF2TK40X_MS_s197_last.pt" | tar -xvf - -C /workspace/cx/runs/

echo "=== Upgrading PARF2TK40X_MS_s300_last.pt (REG) and QBRF2TK40X_MS_s197_last.pt (SK=3) ==="
/venv/main/bin/python -c "
from upgrade_sk3_reg import upgrade_side_a_reg, upgrade_side_b_sk3
upgrade_side_a_reg(
    '/workspace/cx/runs/PARF2TK40X_MS_s300_last.pt',
    '/workspace/cx/runs/PARF2TK40X_G2_REG_s300_last.pt',
    tt_path='/dev/shm/train_tchE8ARTK.npy',
    vt_path='/dev/shm/valid_tchG2A_oof.npy',
    seed=300
)
upgrade_side_b_sk3(
    '/workspace/cx/runs/QBRF2TK40X_MS_s197_last.pt',
    '/workspace/cx/runs/QBRF2TK40X_G2_SK3_s197_last.pt',
    tt_path='/dev/shm/train_tchLTARTK.npy',
    vt_path='/dev/shm/valid_tchG2B_oof.npy',
    seed=197
)
"

echo "=== Packaging RT73_SUPER (6x End-to-End TK40X_MS + G2 + SK3 + REG) ==="
/venv/main/bin/python /workspace/cx/make_csub6_tkspr.py /workspace/cx/sub/RT73_SUPER \
    --aw 0.42,0.42,0.42:0.29,0.29,0.29:0.29,0.29,0.29 \
    --bw 0.40,0.30,0.30 \
    --a /workspace/cx/runs/PARF2TK40X_G2_REG_s96_last.pt \
        /workspace/cx/runs/PARF2TK40X_G2_REG_s197_last.pt \
        /workspace/cx/runs/PARF2TK40X_G2_REG_s300_last.pt \
    --b /workspace/cx/runs/QBRF2TK40X_G2_SK3_s96_last.pt \
        /workspace/cx/runs/QBRF2TK40X_G2_SK3_s197_last.pt \
        /workspace/cx/runs/LXRF2TK40X_G2_SK3_s96_last.pt

cp /workspace/cx/sub/RT73_SUPER.zip /workspace/submission_RT73_super_tk40x6_g2_sk3_reg.zip
ls -lh /workspace/submission_RT73_super_tk40x6_g2_sk3_reg.zip

echo "=== Running check_submission.py on 40 sequences ==="
/venv/main/bin/python /workspace/cx/check_submission.py /workspace/cx/sub/RT73_SUPER 40
