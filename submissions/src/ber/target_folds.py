"""Materialize the linked secondary-record fold membership implied by truth."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .core import Config, read_truth, sha256, stable_int


def unlinked_target_role(target_id: str, config: Config, seed: int) -> str:
    """Stable singleton component assignment for a target absent from truth.

    This is evaluated on demand during gallery streaming, avoiding a 10M-row
    Python mapping and keeping unlinked target placement independent of queries.
    """
    if not target_id.startswith(("S2-", "S3-")):
        raise ValueError("not a secondary target ID")
    key = "unlinked:" + target_id
    if stable_int(key, config.lockbox_seed) / 2**64 < config.lockbox_fraction:
        return "lockbox"
    return f"fold{stable_int(key, seed) % config.folds}"


def materialize(fold_dir: Path, truth_path: Path) -> dict:
    seeds = (17, 43)
    assignments: dict[str, list[tuple[str, str]]] = {}
    for seed in seeds:
        with open(fold_dir / f"folds_seed{seed}.tsv", encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            if next(reader) != ["source1_entity_id", "component_id", "role", "country", "truth_cardinality"]:
                raise ValueError("unexpected fold manifest header")
            for qid, component, role, _, _ in reader:
                assignments.setdefault(qid, []).append((component, role))
    if any(len(v) != len(seeds) for v in assignments.values()):
        raise ValueError("a query is missing a seed assignment")
    writers = []
    files = []
    for seed in seeds:
        f = open(fold_dir / f"linked_target_folds_seed{seed}.tsv", "w", encoding="utf-8", newline="")
        files.append(f)
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("candidate_entity_id", "source1_entity_id", "component_id", "role"))
        writers.append(w)
    count = 0
    try:
        for qid, targets in read_truth(truth_path):
            roles = assignments[qid]
            for target in targets:
                for j, writer in enumerate(writers):
                    component, role = roles[j]
                    writer.writerow((target, qid, component, role))
                count += 1
    finally:
        for f in files:
            f.close()
    result = {"linked_target_rows_per_seed": count, "truth_sha256": sha256(truth_path),
              "files": {str(seed): {"sha256": sha256(fold_dir / f"linked_target_folds_seed{seed}.tsv"),
                                    "bytes": (fold_dir / f"linked_target_folds_seed{seed}.tsv").stat().st_size} for seed in seeds}}
    (fold_dir / "linked_targets.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold-dir", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(materialize(a.fold_dir, a.truth), indent=2))


if __name__ == "__main__":
    main()
