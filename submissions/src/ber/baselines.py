"""Deterministic E00 fixed-rule reference measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import read_truth, sha256


def measure_all_empty(truth_path: Path, out: Path) -> dict:
    queries = empty = edges = 0
    for _, targets in read_truth(truth_path):
        queries += 1
        empty += not targets
        edges += len(targets)
    if not queries:
        raise ValueError("truth has no queries")
    result = {
        "rule": "predict the empty set for every Source-1 entity",
        "queries": queries,
        "empty_truth_queries": empty,
        "truth_edges": edges,
        "macro_f05": empty / queries,
        "truth_sha256": sha256(truth_path),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(measure_all_empty(a.truth, a.out), indent=2))


if __name__ == "__main__":
    main()
