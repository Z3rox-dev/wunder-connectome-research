#!/bin/bash
# Robust fast copy to support box 4 (57115727, RTX 4090, Pennsylvania): zstd streams, staggered ssh launches (sshd MaxStartups), retries, per-slice md5 verification.
# Never stops any machine.
SSH="ssh -p 35768 -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"; H=root@154.68.174.226; D=/workspace/cx/data
cd /workspace/cx; BS=4194304
$SSH $H "mkdir -p /workspace/cx/data /workspace/cx/runs /workspace/cx/logs /workspace/cx/plots" < /dev/null
rsync -a -e "$SSH" *.py *.sh $H:/workspace/cx/
rsync -a -e "$SSH" plots/*.py $H:/workspace/cx/plots/
rsync -a -e "$SSH" runs/pnl*.pt runs/regime_clf.npz runs/VAkr_s96.pt runs/VAkr_s197.pt runs/VAlx_s96.pt runs/VAlx_s197.pt runs/VAlx_s96_last.pt runs/VAlx_s197_last.pt runs/VAlxG_s96.pt runs/VAlxG_s197.pt $H:/workspace/cx/runs/
for n in VAkr_s96 VAkr_s197 VAlx_s96 VAlx_s197; do zstd -1 -T2 -c /dev/shm/q_$n.npz | $SSH $H "zstd -d -c > /dev/shm/q_$n.npz"; sleep 1; done
$SSH $H "pip install -q scipy scikit-learn pandas pyarrow 2>&1 | tail -1" < /dev/null

slice() {   # slice <src> <dst> <skip> <count>: copy one byte range (4 MiB blocks) with retries, verify md5
    local f=$1 dst=$2 sk=$3 ct=$4 a b
    a=$(dd if="$f" bs=$BS skip=$sk count=$ct status=none | md5sum | cut -c1-32)
    for try in 1 2 3 4 5; do
        dd if="$f" bs=$BS skip=$sk count=$ct status=none | zstd -1 -T2 -c | $SSH $H "zstd -d -c | dd of=$dst bs=$BS seek=$sk conv=notrunc status=none"
        b=$($SSH $H "dd if=$dst bs=$BS skip=$sk count=$ct status=none | md5sum | cut -c1-32" < /dev/null)
        [ "$a" = "$b" ] && { echo "ok $dst $sk"; return 0; }
        echo "retry $try $dst $sk"; sleep 5
    done
    echo "FAILED $dst $sk"
}
sendfile() {   # sendfile <src> <dst> <nslices>
    local f=$1 dst=$2 n=$3 sz nb per
    sz=$(stat -c %s "$f"); nb=$(( (sz + BS - 1) / BS )); per=$(( (nb + n - 1) / n ))
    $SSH $H "touch $dst; truncate -s $sz $dst" < /dev/null
    for k in $(seq 0 $((n - 1))); do [ $((k * per)) -lt $nb ] && { slice "$f" "$dst" $((k * per)) $per & sleep 2; }; done
    wait
}
for f in train_unit valid_unit train_seq valid_seq subset_all subset_fit_big2 subset_c1 subset_c1ctrl lt_cluster_train lt_cluster_valid valid_m valid_pm_fromv2 valid_y train_pm train_y; do sendfile data/$f.npy $D/$f.npy 1 & sleep 2; done; wait
for f in train_tch12 valid_tch12 valid_tch12R2 train_tchG valid_tchG train_tchLGR valid_tchLGR; do sendfile /dev/shm/$f.npy $D/$f.npy 1 & sleep 2; done; wait
$SSH $H "cd $D; ln -sf train_tch12.npy train_tch12R2.npy" < /dev/null
echo SMALL_DONE
sendfile data/valid_x.npy $D/valid_x.npy 6
echo VALIDX_DONE
sendfile data/train_x.npy $D/train_x.npy 10
echo TRAINX_DONE
grep -c FAILED logs/sync_s4.log; echo SYNC_DONE
