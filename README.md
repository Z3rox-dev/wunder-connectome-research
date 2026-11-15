# Connectome research recovery backup

> **Aggiornamento finale 2026-11-15:** stato a fine gara (record pubblico 0,67421, `RT174f`), note complete, pacchetti inviati e script di tutte le macchine: vedi [`FINALE_2026-11-15.md`](FINALE_2026-11-15.md). Il resto di questo file descrive il backup del 2026-10-15.

Private snapshot recovered from Vast instance 55620698 on 2026-10-15.

- `cx/`: training, export, evaluation, queue scripts and experiment logs.
- `research-notes/`: Claude research memory and findings.
- `wnn_connectome_starterpack/`: official starter code, metric and documentation (datasets excluded).
- GitHub release `backup-2026-10-15`: model checkpoints, packaged submissions, and standalone submission ZIPs.

## Recovery
Clone this repository on a new training machine. Copy `cx` and `wnn_connectome_starterpack` into `/workspace`. Download `models-and-submissions.tar.gz` from the release and extract into `/workspace` (restores `cx/runs` and `cx/sub`). Download standalone submission ZIPs as needed. Check SHA256SUMS before extracting.

Datasets, generated teacher prediction arrays, Python environments, caches, credentials and raw Claude conversations are excluded. Re-download official datasets and rebuild derived arrays using scripts and research notes. Recreate dependencies from starter requirements and imports in the relevant scripts.

A13: `submission_A13_mingru_t8_onnx_validated.zip`, official local validation 0.6912508110681634. Its public score has not been verified in this backup. A4 public score previously verified: 0.6598; A10: 0.6592; A9: 0.6588. Do not confuse local validation with leaderboard scores.

Training was active while this snapshot was taken. Completed checkpoints and saved logs are preserved; subsequent training progress is not part of this snapshot. No GPU instance was stopped or destroyed.
