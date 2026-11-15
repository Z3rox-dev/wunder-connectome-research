#!/bin/bash
# Support box 4: SUB-MARKET c1 fine-tune specialist (large tick, very active i1; V2 corr .379 vs .45 elsewhere).
# FC1 = VAlx fine-tuned 3 ep lr 2e-4 on the 1022 cluster-1 large-tick train seqs; FC1c = control on 1022 random large-tick train seqs. Seeds 96 and 197.
# Judge V2 large tick per cluster (plots/cluster_eval.py). Never stops any machine; never submits.
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for S in 96 197; do
  K="--sx 256,2048 --kdreg 0.5,0.5,0.5,2 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 3 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.0002 --unmix 1 --sside 48 --hier 128 --seed $S --init runs/VAlx_s$S.pt"
  python train.py --name FC1_s$S $K --subset data/subset_c1.npy > logs/FC1_s$S.log 2>&1 &
  sleep 60; python train.py --name FC1c_s$S $K --subset data/subset_c1ctrl.npy > logs/FC1c_s$S.log 2>&1 &
  wait
done
python eval_mix.py FC1_s96 FC1c_s96 FC1_s197 FC1c_s197 > logs/c1_eval.log 2>&1
python plots/cluster_eval.py VAlx_s96 FC1_s96 FC1c_s96 > logs/c1_cluster.log 2>&1; python plots/cluster_eval.py VAlx_s197 FC1_s197 FC1c_s197 >> logs/c1_cluster.log 2>&1
echo C1_DONE > logs/queue_c1.out
