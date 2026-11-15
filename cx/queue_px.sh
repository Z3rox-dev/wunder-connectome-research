#!/bin/bash
# Local proxies (train + V1 x3, judge V2/holdout/gap) of the 12 single-factor LX variants that are being judged on the SITE (RT14-RT25):
# runs the given comma list 3 at a time through queue_hp3x.sh. Goal: find a local metric that tracks the site for large-tick (B) changes. Never stops machines; never submits.
cd /workspace/cx; L=$1; T=$2; set -- $(echo $L | tr ',' ' ')
while [ $# -gt 0 ]; do grp="$1"; shift; [ $# -gt 0 ] && { grp="$grp,$1"; shift; }; [ $# -gt 0 ] && { grp="$grp,$1"; shift; }; ./queue_hp3x.sh $grp $T; done
echo PX_DONE >> logs/queue_px.out
