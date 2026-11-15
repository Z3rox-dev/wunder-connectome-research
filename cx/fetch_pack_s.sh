#!/bin/bash
# 11-11: fetch the FOURTH-ROUND students (teacher members with CX_QTD=3 + mirror; students without the mirror) from s2 and build the RT89 family (only when no training uses the main GPU).
# Usage: fetch_pack_s.sh [variants...]   variants: a ab b (default: all three)
cd /workspace/cx; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
if ps -eo args | grep -q "[t]rain.py --name"; then echo "a training is running on main: not building"; exit 1; fi
for t in 1 2 3 4 5 6; do timeout 180 rsync -a -e "$SSH" --include='M[AB][12]5SF_s*.pt' --exclude='*' root@ssh6.vast.ai:/workspace/cx/runs/ runs/ < /dev/null && break; sleep 20; done
ls -la --time-style=+%m-%d_%H:%M runs/M[AB][12]5SF_s*.pt 2>/dev/null | grep -v _last | awk '{print $6, $7}'
WA="0.65,0.5,0.4"; WB="0.35,0.5,0.6"
for v in ${@:-a ab b}; do
  case $v in
    a)   ./pack_m.sh RT89a_teach3A_int8 "runs/MA15SF_s96.pt:$WA runs/MA25SF_s197.pt:$WB" ;;
    ab)  ./pack_m.sh RT89ab_teach3AB_int8 "runs/MA15SF_s96.pt:$WA runs/MA25SF_s197.pt:$WB" "0:runs/MB15SF_s96.pt 1:runs/MB25SF_s197.pt" ;;
    b)   ./pack_m.sh RT89b_teach3B_int8 "runs/MA15QF_s96.pt:$WA runs/MA25QF_s197.pt:$WB" "0:runs/MB15SF_s96.pt 1:runs/MB25SF_s197.pt" ;;
  esac
done
