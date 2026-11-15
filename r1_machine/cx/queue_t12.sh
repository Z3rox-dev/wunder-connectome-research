#!/bin/bash
# MAIN-side orchestrator for teacher12 (shared-encoder generation), built and used on the SUPPORT box (main disk is full).
# Waits for MG12S_DONE (main) and NEW7_DONE (support); copies members to support; support builds data/*_tch12.npy and trains
# students T12S_s96 / T12S_s197 (SENC 128, teacher12 KD); pulls them back and evaluates vs SENC_s96/SENC_s197 (teacher10). Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"; R=root@96.241.192.5
until grep -q MG12S_DONE logs/queue_lit7.out 2>/dev/null; do sleep 300; done
until $SSHC $R 'grep -q NEW7_DONE /workspace/cx/logs/queue_new7.out' 2>/dev/null; do sleep 300; done
M="MG12s_d256L3 MG12s_d256L3_s2 SENC_s96 SENC_s197 SENC_s300 SENC_s400 SENC_s500 SE192_s96"
for n in MG12s_d256L3 MG12s_d256L3_s2 SENC_s197 SENC_s500 SE192_s96; do rsync -az -e "$SSHC" runs/$n.pt $R:/workspace/cx/runs/; done
cat > /tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/support_t12.sh <<EOS
#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py 12 $M > logs/teacher12.log 2>&1
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --senc 128"
python train.py --name T12S_s96 \$B --seed 96 > logs/T12S_s96.log 2>&1 &
sleep 120; python train.py --name T12S_s197 \$B --seed 197 > logs/T12S_s197.log 2>&1 &
wait; echo T12_DONE
EOS
rsync -az -e "$SSHC" /tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/support_t12.sh $R:/workspace/cx/queue_t12s.sh
$SSHC $R 'cd /workspace/cx; chmod +x queue_t12s.sh; setsid nohup ./queue_t12s.sh > logs/queue_t12s.out 2>&1 < /dev/null &'
echo LAUNCHED_T12
until $SSHC $R 'grep -q T12_DONE /workspace/cx/logs/queue_t12s.out' 2>/dev/null; do sleep 600; done
rsync -az -e "$SSHC" $R:/workspace/cx/runs/T12S_s96.pt $R:/workspace/cx/runs/T12S_s197.pt runs/; rsync -az -e "$SSHC" $R:/workspace/cx/logs/T12S_s96.log $R:/workspace/cx/logs/T12S_s197.log $R:/workspace/cx/logs/teacher12.log logs/
python eval_mix.py T12S_s96 T12S_s197 SENC_s96 SENC_s197 > logs/t12_eval.log 2>&1
python paired_boot.py SENC_s96 T12S_s96 > logs/t12_boot1.log 2>&1; python paired_boot.py SENC_s197 T12S_s197 > logs/t12_boot2.log 2>&1; echo T12A_DONE
