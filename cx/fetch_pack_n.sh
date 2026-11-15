#!/bin/bash
# 11-10: fetch the SECOND-ROUND mirror students (mirror on all regimes, 12-epoch members) from s2 and build the RT87 family (only when no training uses the main GPU).
# Usage: fetch_pack_n.sh [variants...]   variants: a ab b a2 (default: a ab b a2)
cd /workspace/cx; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
if ps -eo args | grep -q "[t]rain.py --name"; then echo "a training is running on main: not building"; exit 1; fi
for t in 1 2 3 4 5 6; do timeout 180 rsync -a -e "$SSH" --include='M[AB][12]5NF_s*.pt' --exclude='*' root@ssh6.vast.ai:/workspace/cx/runs/ runs/ < /dev/null && break; sleep 20; done
ls runs/M[AB][12]5NF_s*.pt 2>/dev/null | grep -v _last | tr '\n' ' '; echo
WA="0.65,0.5,0.4"; WB="0.35,0.5,0.6"
for v in ${@:-a ab b a2}; do
  case $v in
    a)   ./pack_m.sh RT87a_mirror2A_int8 "runs/MA15NF_s96.pt:$WA runs/MA25NF_s197.pt:$WB" ;;
    ab)  ./pack_m.sh RT87ab_mirror2AB_int8 "runs/MA15NF_s96.pt:$WA runs/MA25NF_s197.pt:$WB" "0:runs/MB15NF_s96.pt 1:runs/MB25NF_s197.pt" ;;
    b)   ./pack_m.sh RT87b_mirror2B_int8 "runs/MA15QF_s96.pt:$WA runs/MA25QF_s197.pt:$WB" "0:runs/MB15NF_s96.pt 1:runs/MB25NF_s197.pt" ;;
    a2)  ./pack_m.sh RT87a2_mirror2A_seed300_int8 "runs/MA15NF_s300.pt:$WA runs/MA25NF_s197.pt:$WB" ;;
  esac
done
