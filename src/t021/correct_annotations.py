"""Archive v1 and correct page-zero strata without resampling any frozen ID."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from src.t021.prepare import OUT, ROOT, canonical, metadata_cohort, read_rows, sha, verify_freeze

NAMES = ("cohort.jsonl", "common200.jsonl", "smoke.jsonl", "freeze.json")


def ensure_before_grades(output):
    """Probe-only judging is permitted; formal generation and smoke grades are not."""
    prohibited = []
    for directory in (output / "formal", output / "formal_snapshots"):
        if directory.exists():
            prohibited.extend(path for path in directory.rglob("*.jsonl") if path.read_bytes().strip())
    smoke = output / "smoke"
    if smoke.exists():
        for pattern in ("scores*.jsonl", "*.requests.jsonl"):
            prohibited.extend(path for path in smoke.rglob(pattern) if path.read_bytes().strip())
    if prohibited:
        raise RuntimeError("Metadata migration requires no formal rows or smoke judging: " + ", ".join(map(str, sorted(set(prohibited)))))
    return {"formal_rows_absent": True, "smoke_case_grades_absent": True,
            "smoke_judge_requests_absent": True, "standalone_judge_probes_allowed": True}


def archive_v1(output=OUT):
    output = Path(output)
    ensure_before_grades(output)
    current = read_rows(output / "freeze.json")
    if current.get("version") != "T021_metadata_freeze_v1":
        raise ValueError("Archive step requires the untouched v1 freeze")
    archived = output / "metadata_v1"
    manifest_path = archived / "archive_manifest.json"
    paths = {name: output / name for name in NAMES}
    paths["prepare.py"] = ROOT / "src/t021/prepare.py"
    if manifest_path.exists():
        manifest = read_rows(manifest_path)
        for name, expected in manifest["files"].items():
            if sha(archived / name) != expected:
                raise ValueError("Archived v1 hash mismatch: " + name)
        for name in NAMES:
            if sha(output / name) != manifest["files"][name]:
                raise ValueError("Live v1 differs from archived v1: " + name)
        return manifest
    if paths["prepare.py"].is_file() and sha(paths["prepare.py"]) != current["preparation_code_sha256"]:
        raise ValueError("Original prepare source must be archived before it is edited")
    verify_freeze(output)
    archived.mkdir(parents=True, exist_ok=True)
    for name, source in paths.items():
        with (archived / name).open("xb") as handle:
            handle.write(source.read_bytes())
    manifest = {"version": "T021_metadata_v1_archive", "archived_utc": datetime.now(timezone.utc).isoformat(),
                "archived_before_prepare_edit": True, "files": {name: sha(archived / name) for name in paths}}
    with manifest_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def migrate(output=OUT):
    output = Path(output)
    live = read_rows(output / "freeze.json")
    if live.get("version") == "T021_metadata_freeze_v2":
        return verify_freeze(output)
    guard = ensure_before_grades(output)
    archive = archive_v1(output)
    archived = output / "metadata_v1"
    original = read_rows(archived / "freeze.json")
    old = read_rows(archived / "cohort.jsonl")
    new = metadata_cohort(read_rows(original["dataset"]))
    new_by_id = {row["sample_id"]: row for row in new}
    changes = []
    for before, after in zip(old, new):
        if before["sample_id"] != after["sample_id"] or before["input"] != after["input"] or before["input_sha256"] != after["input_sha256"]:
            raise ValueError("Metadata-only migration changed an input or identity")
        if before != after:
            changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
            if not changed <= {"group", "evidence_page_count"}:
                raise ValueError("Unexpected metadata correction: " + str(changed))
            changes.append({"sample_id": before["sample_id"], "original_evidence_pages": before["input"]["evidence_pages"],
                            "old_group": before["group"], "new_group": after["group"],
                            "old_evidence_page_count": before["evidence_page_count"],
                            "new_evidence_page_count": after["evidence_page_count"]})
    if [row["sample_id"] for row in changes] != ["mmlb-0144", "mmlb-0189", "mmlb-0941"]:
        raise ValueError("Unexpected set of page-zero corrections")
    common_ids = [row["sample_id"] for row in read_rows(archived / "common200.jsonl")]
    smoke_ids = [row["sample_id"] for row in read_rows(archived / "smoke.jsonl")]
    common = [new_by_id[sid] for sid in common_ids]
    smoke = [new_by_id[sid] for sid in smoke_ids]
    if common_ids != original["common_ids"] or smoke_ids != original["smoke_ids"]:
        raise ValueError("Original frozen membership is inconsistent")
    full_counts, common_counts = dict(Counter(row["group"] for row in new)), dict(Counter(row["group"] for row in common))
    if full_counts != {"NA": 244, "single": 477, "multi": 358, "unannotated": 12}:
        raise ValueError("Unexpected full v2 strata")
    if common_counts != {"NA": 45, "single": 87, "multi": 65, "unannotated": 3}:
        raise ValueError("Unexpected common v2 strata")
    updated = datetime.now(timezone.utc).isoformat()
    values = {"cohort.jsonl": new, "common200.jsonl": common, "smoke.jsonl": smoke}
    bodies = {name: b"".join(canonical(row) + b"\n" for row in rows) for name, rows in values.items()}
    import hashlib
    manifest = {**original, "version": "T021_metadata_freeze_v2", "metadata_updated_utc": updated,
                "original_selection_created_utc": original["created_utc"],
                "stratum_rule": "NA by answer label; otherwise unique positive integer evidence-page annotations: 0=unannotated, 1=single, >=2=multi; page zero is invalid",
                "full_strata": full_counts, "common_strata": common_counts,
                "smoke_strata": dict(Counter(row["group"] for row in smoke)),
                "files": {name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()},
                "preparation_code_sha256": sha(ROOT / "src/t021/prepare.py"),
                "parent_freeze_sha256": archive["files"]["freeze.json"],
                "parent_archive_manifest_sha256": sha(archived / "archive_manifest.json"),
                "parent_files": archive["files"],
                "metadata_correction": {"metadata_only": True, "resampled": False, "common_ids_unchanged": True,
                    "smoke_ids_unchanged": True, "dataset_inputs_unchanged": True,
                    "reason": "Three answerable rows have evidence_pages=[0], which is not a valid physical page",
                    "changes": changes, "common_affected_ids": [row["sample_id"] for row in changes if row["sample_id"] in common_ids],
                    "smoke_affected_ids": [], "guard": guard, "migration_code_sha256": sha(Path(__file__))}}
    # Replace only after the complete original archive and new bodies exist.
    for name, body in bodies.items():
        staging = output / (name + ".metadata-v2.tmp")
        staging.write_bytes(body)
        os.replace(staging, output / name)
    staging = output / "freeze.json.metadata-v2.tmp"
    staging.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(staging, output / "freeze.json")
    return verify_freeze(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-only", action="store_true", help="Save original source before editing prepare.py")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    value = archive_v1(args.output_dir) if args.archive_only else migrate(args.output_dir)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
