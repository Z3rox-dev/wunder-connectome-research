#!/bin/bash
# LRU EIGENVALUE-INIT variants (main; Orvieto et al. 2023): long memory (|lam| .99-.9999), short (.5-.99), oscillatory (phase up to pi); LE8F recipe,
# seed 96, serial; judged as singles (r3) and inside E8 (+1 member) vs default LE8LRU_s96 (.6892, r3 .4362; E8+1 .6925). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1 CX_NOPIN=1
until [ -s runs/QL_s197_last.pt ] && ! pgrep -f "name QL_s197" > /dev/null; do sleep 30; done
for v in "LRULONG -a990-b9999" "LRUSHORT -a500-b9900" "LRUOSC -p100"; do set -- $v
  ./queue_lab.sh $1 0 "--epochs 8 --cell lru-N128$2 --hid 256 --layers 3 --graph 1 --compile 0 --teacher data/train_tch10.npy" 96
done
E8=LE8F_s96+LE8F_s197+LE8F_s300+LE8F_s400+LE8F_s500+LE8F_s600
{ python plots/v2abs.py LRULONG_s96 LRUSHORT_s96 LRUOSC_s96 LE8LRU_s96; python plots/v2ens.py $E8+LE8LRU_s96 $E8+LRULONG_s96 $E8+LRUSHORT_s96 $E8+LRUOSC_s96 $E8+LE8LRU_s96+LRULONG_s96 $E8+LE8LRU_s96+LE8LRU_s197; } > logs/lruinit.log 2>&1
rm -f /dev/shm/q_LRULONG_s96.npz /dev/shm/q_LRUSHORT_s96.npz /dev/shm/q_LRUOSC_s96.npz 2>/dev/null
echo LRUINIT_DONE >> logs/queue_lab.out
