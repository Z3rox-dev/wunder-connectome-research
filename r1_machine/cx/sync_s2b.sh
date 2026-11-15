#!/bin/bash
# Fast copy to support box 2 (57067954): zstd-compressed (ratio ~3.9) parallel ssh streams. Never stops any machine.
SSH="ssh -p 7774 -o StrictHostKeyChecking=no -o ConnectTimeout=20"; H=root@142.115.153.129
cd /workspace/cx
send() {    # send <src> <dst path on remote>  (whole file, one compressed stream)
    zstd -1 -T2 -c "$1" | $SSH $H "zstd -d -c > $2" < /dev/stdin
}
sendpar() { # sendpar <src> <dst> <nslices>: byte ranges in parallel, written in place
    local f=$1 dst=$2 n=$3 sz bs=4194304 nb per
    sz=$(stat -c %s "$f"); nb=$(( (sz + bs - 1) / bs )); per=$(( (nb + n - 1) / n ))
    $SSH $H "truncate -s $sz $dst" < /dev/null
    for k in $(seq 0 $((n - 1))); do
        ( dd if="$f" bs=$bs skip=$((k * per)) count=$per status=none | zstd -1 -T2 -c | $SSH $H "zstd -d -c | dd of=$dst bs=$bs seek=$((k * per)) conv=notrunc status=none" ) &
    done
    wait
}
D=/workspace/cx/data
for f in train_unit valid_unit train_seq valid_seq subset_all valid_m valid_y train_y train_pm valid_pm_fromv2; do send data/$f.npy $D/$f.npy & done
for f in train_tch12 valid_tch12 valid_tch12R2 train_tchG valid_tchG train_tchLGR valid_tchLGR; do send /dev/shm/$f.npy $D/$f.npy & done
wait
$SSH $H "cd $D; ln -sf train_tch12.npy train_tch12R2.npy" < /dev/null
echo SMALL_DONE
sendpar data/valid_x.npy $D/valid_x.npy 8
echo VALIDX_DONE
sendpar data/train_x.npy $D/train_x.npy 12
echo TRAINX_DONE
# verify sizes + md5 of a few slices
for f in valid_x train_x train_y train_tchLGR; do l=$(stat -c %s data/$f.npy 2>/dev/null || stat -c %s /dev/shm/$f.npy); r=$($SSH $H "stat -c %s $D/$f.npy" < /dev/null); echo "$f local $l remote $r"; done
for off in 0 5000 11000; do a=$(dd if=data/train_x.npy bs=4M skip=$off count=2 status=none | md5sum | cut -c1-12); b=$($SSH $H "dd if=$D/train_x.npy bs=4M skip=$off count=2 status=none | md5sum | cut -c1-12" < /dev/null); echo "slice $off $a $b"; done
echo SYNC_DONE
