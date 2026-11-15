#!/bin/bash
# 4th label-member family for teacher diversity (support-3; Gontijo-Lopes et al. 2022: divergent models -> uncorrelated errors, even weaker models help):
# GRU-cell blocks (mingru-H192-g1 = cuDNN GRU inside the same block), LE8F recipe, seeds 96/197 (serial). Judge on main: E8 + T4 + L3 (+ 2 GRU). Waits LRUA2_DONE.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
until grep -qx LRUA2_DONE logs/queue_lab.out; do sleep 30; done
for s in 96 197; do ./queue_lab.sh LE8GRU 0 "--epochs 8 --cell mingru-H192-g1 --graph 1" $s; done
echo GRU_DONE >> logs/queue_lab.out
