#!/bin/bash
# F-STEP mask floor sweep (public repo yejin-angela-moon/wunder_connectome: unscored weight .06 in valid fine-tuning gave +.0045 vs +.0016 uniform): train-only students STETT_s96/s197 fine-tuned on V1 (WFT recipe) with --maskfloor f in {0,.03,.1(ref=WFT),.3}; judged on V2 (in-period, the A-side judge that tracks the site).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
H="--validonly true --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --fast 1 --graph 1 --sx 256,2048 --teacher /dev/shm/train_tchETT.npy"
for f in 0 0.03 0.3; do for s in 96 197; do
  python train.py --name FF${f/./}_s$s $H --maskfloor $f --init runs/STETT_s${s}_last.pt --seed 7 > logs/FF${f/./}_s$s.log 2>&1 || { echo FFLOOR_FAIL >> logs/queue_lab.out; exit 1; }
done; done
python eval_mix.py FF0_s96 FF0_s197 FF003_s96 FF003_s197 FF03_s96 FF03_s197 WFT_s96_last WFT_s197_last > /dev/null 2>&1
python plots/v2abs.py STETT_s96 STETT_s197 WFT_s96_last WFT_s197_last FF0_s96 FF0_s197 FF003_s96 FF003_s197 FF03_s96 FF03_s197 > logs/ffloor.log 2>&1
echo FFLOOR_DONE >> logs/queue_lab.out
