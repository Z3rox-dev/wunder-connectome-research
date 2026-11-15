"""Read-only campaign inventory; --final requires all fixed results to exist.

Never launches training, changes frozen protocols, or scores partial ensembles.
The successful-run count excludes the archived CUDA failure and diagnostic runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (300, 400, 500, 600)
GROUPS = {"replay": ("methods", "LITRP"), "rdrop": ("rdrop", "LITRD"),
          "dae": ("dae", "LITDAE")}
REPORTS = {"replay": HERE / "methods/results/screen_summary.json",
           "rdrop": HERE / "rdrop/evaluation/rdrop_final.json",
           "dae": HERE / "dae/evaluation/dae_final.json"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path):
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def inventory(final=False):
    runs = {}
    totals = {}
    intervals = []
    for group, (folder, prefix) in GROUPS.items():
        complete = 0
        for seed in SEEDS:
            for arm in (0, 1):
                name = f"{prefix}{arm}_s{seed}"
                path = HERE / folder / "results" / f"{name}.status.json"
                record = {"group": group, "state": "not_started"}
                if path.exists():
                    record["status"] = artifact(path)
                    record["metadata"] = meta = json.loads(path.read_text())
                    record["state"] = meta["state"]
                    if meta["state"] == "complete":
                        assert meta["exit_code"] == 0, name
                        complete += 1
                        record["checkpoints"] = [
                            artifact(ROOT / "runs" / f"{name}{suffix}")
                            for suffix in (".pt", "_last.pt")]
                        if meta.get("remote_logistics"):
                            receipt_path = HERE / "remote_setup/imports" / f"{name}.import.json"
                            receipt = json.loads(receipt_path.read_text())
                            assert receipt["original_remote_status_sha256"] == sha(path)
                            for imported_path, expected_hash in receipt["files"].items():
                                assert sha(imported_path) == expected_hash, imported_path
                            record["remote_import_receipt"] = artifact(receipt_path)
                        intervals.append((meta["start"], meta["end"], name))
                if final:
                    assert record["state"] == "complete", f"Incomplete: {name}"
                runs[name] = record
        totals[group] = {"completed": complete, "planned": 8}
    reports = {}
    for group, path in REPORTS.items():
        reports[group] = artifact(path) if path.exists() else None
        if final:
            assert reports[group], f"Missing final report: {path}"

    failed = HERE / "rdrop/diagnostics/failed_attempt1/LITRD0_s300.status.json"
    failures = []
    if failed.exists():
        meta = json.loads(failed.read_text())
        assert meta["state"] == "failed" and meta["exit_code"] != 0
        failures.append({"status": artifact(failed), "metadata": meta,
                         "interpretation": "Runtime failure before first evaluation; not a predictive result."})
        intervals.append((meta["start"], meta["end"], "LITRD0_s300_failed_attempt1"))
    # This bound concerns campaign training processes, not QA/inference jobs.
    events = sorted((datetime.fromisoformat(t), change, name)
                    for start, end, name in intervals
                    for t, change in ((start, 1), (end, -1)))
    active = peak = 0
    for _, change, _ in events:
        active += change
        peak = max(peak, active)
    assert active == 0 and peak <= 3
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete" if final else "inventory_only",
        "totals": totals, "successful_training_runs": sum(t["completed"] for t in totals.values()),
        "failed_training_attempts": len(failures), "runs": runs, "failures": failures,
        "final_reports": reports, "max_simultaneous_completed_training_attempts": peak,
        "summed_successful_training_seconds": sum(r.get("metadata", {}).get("seconds", 0)
                                                  for r in runs.values() if r["state"] == "complete"),
        "scope_notes": [
            "Replay uses one-epoch adaptation, V1 only; the other two methods use eight-epoch training and fixed V2 evaluation.",
            "R-Drop alpha1 seed300 retained its original runtime wrapper; the other seven used reviewed private pools and tensor-reference release. Numerical parity and stress evidence are in rdrop/diagnostics/.",
            "No public submission was generated by this inventory script.",
            "Final report artifacts include all fixed comparisons; this manifest does not select precision, seeds, regimes or blends.",
            "Diagnostic stress/smoke updates are separate from the 24 planned predictive experiments."
        ],
    }
    evidence_paths = [
        "remote_setup/dataset_equivalence.json", "remote_setup/setup_summary.json",
        "remote_setup/clone_manifest.json", "remote_setup/verified_environment.json",
        "remote_setup/dae_relocation.diff", "remote_setup/dae_relocation_cpu_review.json",
        "remote_setup/remote_reports/operational_launch.json",
        "remote_setup/remote_reports/remote_logistics_manifest.json",
        "remote_setup/remote_reports/remote_local_smoke_comparison.json",
        "rdrop/diagnostics/continuation_clearance.json",
        "rdrop/diagnostics/DIAGNOSTIC_REPORT.json",
    ]
    result["operational_evidence"] = [artifact(HERE / p) for p in evidence_paths if (HERE / p).exists()]
    if final:
        assert result["successful_training_runs"] == 24
        assert result["failed_training_attempts"] == 1, 'Preserve the known archived CUDA failure.'
        assert len(result["operational_evidence"]) == len(evidence_paths)
    return result


def write_final_manifest(result):
    assert result["status"] == "complete"
    assert result["successful_training_runs"] == 24 and result["failed_training_attempts"] == 1
    path = HERE / "campaign_manifest.json"
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    partial.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    result = inventory(args.final)
    if args.final:
        write_final_manifest(result)
    print(json.dumps({k: result[k] for k in ("status", "totals", "successful_training_runs",
                     "failed_training_attempts", "max_simultaneous_completed_training_attempts")}, indent=2))


if __name__ == "__main__":
    main()
