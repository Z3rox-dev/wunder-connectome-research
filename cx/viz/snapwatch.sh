#!/bin/bash
# copies runs/<name>_last.pt every time it is rewritten (one copy per eval) -> viz/snaps/<name>/<mtime>.pt
cd /workspace/cx
while true; do
  alive=0
  for n in VAsxL_s96 VAlx_s96; do
    f=runs/${n}_last.pt
    [ -f "$f" ] || continue
    m=$(stat -c %Y "$f")
    d=viz/snaps/$n/$m.pt
    if [ ! -f "$d" ] && [ $(( $(date +%s) - m )) -ge 5 ]; then cp "$f" "$d"; fi
    ps aux | grep -q "[t]rain.py --name $n " && alive=1
  done
  [ $alive -eq 0 ] && break
  sleep 15
done
echo SNAPWATCH_DONE
