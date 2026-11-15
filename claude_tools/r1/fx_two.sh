#!/bin/bash
# two clean judges side by side: fx_two.sh BASE NAME... [G=A+B ...]   (hold files are T_NAME, V2 files NAME)
cd /workspace/cx; PY=/venv/main/bin/python
H=(); for a in "$@"; do
  if [[ "$a" == *"="* ]]; then l="${a%%=*}"; r="${a#*=}"; r2=$(echo "$r" | sed -E 's/(^|\+)/\1T_/g'); H+=("$l=$r2"); else H+=("T_$a"); fi
done
echo "######## TRAIN PERIOD (hold, soft mask)"; $PY fx_hj.py "${H[@]}" | sed -n '/== global hold/,$p'
echo "######## VALID PERIOD (V2, true mask)"; $PY fx_vj.py "$@" | sed -n '/^ \{22\}/,$p'
