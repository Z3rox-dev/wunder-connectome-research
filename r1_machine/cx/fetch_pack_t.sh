#!/bin/bash
# 11-11: fetch the FIFTH-ROUND students (16-epoch mirror members in the teacher; students without the mirror) from s2 and build the RT90 family (only when no training uses the main GPU).
# Usage: fetch_pack_t.sh [variants...]   variants: a ab b (default: all three)
cd /workspace/cx; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
if ps -eo args | grep -q "[t]rain.py --name"; then echo "a training is running on main: not building"; exit 1; fi
for t in 1 2 3 4 5 6; do timeout 180 rsync -a -e "$SSH" --include='M[AB][12]5TF_s*.pt' --exclude='*' root@ssh6.vast.ai:/workspace/cx/runs/ runs/ < /dev/null && break; sleep 20; done
ls -la --time-style=+%m-%d_%H:%M runs/M[AB][12]5TF_s*.pt 2>/dev/null | grep -v _last | awk '{print $6, $7}'
WA="0.65,0.5,0.4"; WB="0.35,0.5,0.6"
for v in ${@:-a ab b}; do
  case $v in
    a)   ./pack_m.sh RT90a_teach16A_int8 "runs/MA15TF_s96.pt:$WA runs/MA25TF_s197.pt:$WB" ;;
    ab)  ./pack_m.sh RT90ab_teach16AB_int8 "runs/MA15TF_s96.pt:$WA runs/MA25TF_s197.pt:$WB" "0:runs/MB15TF_s96.pt 1:runs/MB25TF_s197.pt" ;;
    b)   ./pack_m.sh RT90b_teach16B_int8 "runs/MA15QF_s96.pt:$WA runs/MA25QF_s197.pt:$WB" "0:runs/MB15TF_s96.pt 1:runs/MB25TF_s197.pt" ;;
  esac
done
