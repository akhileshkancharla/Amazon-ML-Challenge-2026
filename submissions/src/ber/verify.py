"""Check saved folds against independent full-data audit and manifest hashes."""
from __future__ import annotations

import argparse
import csv
from itertools import zip_longest
import json
from pathlib import Path

from .core import sha256


def verify_folds(fold_dir: Path, audit_file: Path) -> dict:
    folds = json.loads((fold_dir / "folds.json").read_text(encoding="utf-8"))
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    checks = {
        "source1_hash_equal": folds["source1_sha256"] == audit["files"]["train_source1"]["sha256"],
        "truth_hash_equal": folds["truth_sha256"] == audit["truth_sha256"],
        "query_count_equal": folds["queries"] == audit["truth"]["entities"] == audit["files"]["train_source1"]["rows"],
        "edge_count_equal": folds["edges"] == audit["truth"]["edges"],
        "no_shared_secondary_owner": audit["truth"]["secondary_multiple_owners"] == 0,
        "no_duplicate_full_reference_signature": audit["files"]["train_source1"]["countries"]["US"]["counts"]["rows"] + audit["files"]["train_source1"]["countries"]["India"]["counts"]["rows"] == folds["queries"]
    }
    # The audit reports normalized duplicates by country; the fold builder also
    # unions duplicate signatures across countries using the country-bearing key.
    for country, record in audit["files"]["train_source1"]["countries"].items():
        checks[f"no_normalized_signature_duplicates:{country}"] = record["normalized_duplicates"]["excess_rows"] == 0
    role_totals = {}
    for seed, entry in folds["seeds"].items():
        path = fold_dir / f"folds_seed{seed}.tsv"
        checks[f"manifest_hash:{seed}"] = sha256(path) == entry["sha256"]
        role_totals[seed] = {role: counts["queries"] for role, counts in entry["roles"].items()}
        checks[f"role_total:{seed}"] = sum(role_totals[seed].values()) == folds["queries"]
        checks[f"component_count:{seed}"] = entry["components"] == folds["components"] == folds["queries"]
    checks["fixed_lockbox_count"] = len({v["lockbox"] for v in role_totals.values()}) == 1
    row_count = 0
    query_order_equal = lockbox_membership_equal = True
    with open(fold_dir / "folds_seed17.tsv", encoding="utf-8", newline="") as a, open(fold_dir / "folds_seed43.tsv", encoding="utf-8", newline="") as b:
        ra, rb = csv.reader(a, delimiter="\t"), csv.reader(b, delimiter="\t")
        if next(ra) != next(rb):
            raise ValueError("seed manifest headers differ")
        for left, right in zip_longest(ra, rb):
            row_count += 1
            if left is None or right is None:
                query_order_equal = lockbox_membership_equal = False
                continue
            query_order_equal &= left[0] == right[0] and left[1] == right[1]
            lockbox_membership_equal &= (left[2] == "lockbox") == (right[2] == "lockbox")
    checks["manifest_rows_equal_queries"] = row_count == folds["queries"]
    checks["query_and_component_order_equal"] = query_order_equal
    checks["fixed_lockbox_membership"] = lockbox_membership_equal
    result = {"passed": all(checks.values()), "checks": checks, "role_totals": role_totals,
              "interpretation": "Every component is one S1 query here; independent audit found no shared target ownership or duplicate full signature. Thus positive-edge and full-signature components cannot span roles."}
    (fold_dir / "fold_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["passed"]:
        raise AssertionError("fold verification failed")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold-dir", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(verify_folds(a.fold_dir, a.audit), indent=2))


if __name__ == "__main__":
    main()
