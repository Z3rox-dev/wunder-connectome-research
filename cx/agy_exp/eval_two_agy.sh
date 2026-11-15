#!/bin/bash
# Dual clean judge side-by-side: eval_two_agy.sh BASE NAME... [G=A+B | G=A:w+B:w]
#   hold files: /dev/shm/pred_hold/T_<NAME>.npy
#   V2 files:   /dev/shm/pred_v2/<NAME>.npy (or /dev/shm/pred/<NAME>.npy)
cd /workspace/cx
PY=/venv/main/bin/python
H=()
for a in "$@"; do
  if [[ "$a" == *"="* ]]; then
    l="${a%%=*}"
    r="${a#*=}"
    r2=$(echo "$r" | sed -E 's/(^|\+)/\1T_/g')
    H+=("$l=$r2")
  else
    H+=("T_$a")
  fi
done
echo "######## TRAIN PERIOD (hold, soft mask)"
$PY agy_exp/fx_hj.py "${H[@]}" | sed -n '/== global hold/,$p'
echo "######## VALID PERIOD (V2, true mask)"
$PY agy_exp/eval_v2_agy.py "$@" | sed -n '/^ \{22\}/,$p'
