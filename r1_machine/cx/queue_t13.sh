#!/bin/bash
# MAIN-side orchestrator for teacher13 (hierarchical generation), built and used on the SUPPORT box.
# Waits for MG13H_DONE (main) and T12H_DONE (support); copies members; support builds data/*_tch13.npy and trains T13H_s96 / T13H_s197 (HIER students, teacher13 KD);
# pulls them back and evaluates vs T12H / HIER / UT10 twins. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"; R=root@96.241.192.5
until grep -q MG13H_DONE logs/queue_lit14.out 2>/dev/null; do sleep 300; done
until $SSHC $R 'grep -q T12H_DONE /workspace/cx/logs/queue_t12h.out' 2>/dev/null; do sleep 300; done
for n in MG13h_d256L3 MG13h_d256L3_s2 HIER_s400 HIER_s300; do rsync -az -e "$SSHC" runs/$n.pt $R:/workspace/cx/runs/; done
M="MG13h_d256L3 MG13h_d256L3_s2 MG12s_d256L3 MG12s_d256L3_s2 T12H_s96 T12H_s197 T12S_s300 HIER_s400"
cat > /tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/support_t13.sh <<EOS
#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python teacher.py 13 $M > logs/teacher13.log 2>&1
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch13.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name T13H_s96 \$B --seed 96 > logs/T13H_s96.log 2>&1 &
sleep 120; python train.py --name T13H_s197 \$B --seed 197 > logs/T13H_s197.log 2>&1 &
wait; echo T13_DONE
EOS
rsync -az -e "$SSHC" /tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/support_t13.sh $R:/workspace/cx/queue_t13s.sh
$SSHC $R 'cd /workspace/cx; chmod +x queue_t13s.sh; setsid nohup ./queue_t13s.sh > logs/queue_t13s.out 2>&1 < /dev/null &'
echo LAUNCHED_T13
until $SSHC $R 'grep -q T13_DONE /workspace/cx/logs/queue_t13s.out' 2>/dev/null; do sleep 600; done
rsync -az -e "$SSHC" $R:/workspace/cx/runs/T13H_s96.pt $R:/workspace/cx/runs/T13H_s197.pt runs/; rsync -az -e "$SSHC" $R:/workspace/cx/logs/T13H_s96.log $R:/workspace/cx/logs/T13H_s197.log $R:/workspace/cx/logs/teacher13.log logs/
python eval_mix.py T13H_s96 T13H_s197 T12H_s96 T12H_s197 HIER_s96 HIER_s197 > logs/t13_eval.log 2>&1
python paired_boot.py T12H_s96 T13H_s96 > logs/t13_boot1.log 2>&1; python paired_boot.py T12H_s197 T13H_s197 > logs/t13_boot2.log 2>&1; echo T13A_DONE
