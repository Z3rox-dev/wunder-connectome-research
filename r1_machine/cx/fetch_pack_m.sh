#!/bin/bash
# 11-10: fetch the "mirror" students from s2 and build the RT86 family (run on main ONLY when no training uses the main GPU: the builder computes tables on the GPU).
# Usage: fetch_pack_m.sh [variants...]   variants: a ab b abg a2 (default: a ab b)
cd /workspace/cx; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
if ps -eo args | grep -q "[t]rain.py --name"; then echo "a training is running on main: not building"; exit 1; fi
for t in 1 2 3 4; do timeout 180 rsync -a -e "$SSH" --include='M[AB][12]5M[FG]_s*.pt' --exclude='*' root@ssh6.vast.ai:/workspace/cx/runs/ runs/ < /dev/null && break; sleep 15; done
ls runs/M[AB][12]5M[FG]_s*.pt 2>/dev/null | grep -v _last | tr '\n' ' '; echo
WA="0.65,0.5,0.4"; WB="0.35,0.5,0.6"
for v in ${@:-a ab b}; do
  case $v in
    a)   ./pack_m.sh RT86a_mirrorA_int8 "runs/MA15MF_s96.pt:$WA runs/MA25MF_s197.pt:$WB" ;;
    ab)  ./pack_m.sh RT86ab_mirrorAB_int8 "runs/MA15MF_s96.pt:$WA runs/MA25MF_s197.pt:$WB" "0:runs/MB15MF_s96.pt 1:runs/MB25MF_s197.pt" ;;
    b)   ./pack_m.sh RT86b_mirrorB_int8 "runs/MA15QF_s96.pt:$WA runs/MA25QF_s197.pt:$WB" "0:runs/MB15MF_s96.pt 1:runs/MB25MF_s197.pt" ;;
    abg) ./pack_m.sh RT86abg_mirrorAB_Fmir_int8 "runs/MA15MG_s96.pt:$WA runs/MA25MG_s197.pt:$WB" "0:runs/MB15MG_s96.pt 1:runs/MB25MG_s197.pt" ;;
    a2)  ./pack_m.sh RT86a2_mirrorA_seed300_int8 "runs/MA15MF_s300.pt:$WA runs/MA25MF_s197.pt:$WB" ;;
  esac
done
