#!/bin/bash
# off-box backup of main's essentials (main contract ends 11-09, before the 11-15 deadline): all submission zips, code, kernels, plots scripts,
# checkpoints, notes -> /workspace/backup_main/ on support-2 and support-3 (rsync, incremental). Never stops machines.
cd /workspace
for hp in "7774 root@142.115.153.129" "15893 root@183.88.235.132"; do set -- $hp
  SSH="ssh -p $1 -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"
  $SSH $2 "mkdir -p /workspace/backup_main/cx" < /dev/null
  rsync -a -e "$SSH" /workspace/submission_*.zip $2:/workspace/backup_main/
  rsync -a -e "$SSH" --include='*.py' --include='*.sh' --include='*.md' --exclude='*' /workspace/cx/ $2:/workspace/backup_main/cx/
  rsync -a -e "$SSH" /workspace/cx/cmg /workspace/cx/runs $2:/workspace/backup_main/cx/
  rsync -a -e "$SSH" --include='*.py' --exclude='*' /workspace/cx/plots/ $2:/workspace/backup_main/cx/plots/
  rsync -a -e "$SSH" /root/.claude/projects/-workspace/memory/ $2:/workspace/backup_main/memory/
  echo "backup to $2 done $(date -u)"
done
