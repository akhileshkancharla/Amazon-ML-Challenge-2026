"""Freeze input, code, configuration and output checksums after a completed run."""
from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import sys
from pathlib import Path

from .core import sha256


def collect(data: Path, gallery: Path, run: Path, config: Path) -> dict:
    required = [run / name for name in ("candidate_manifest.tsv", "query_summary.jsonl", "raw_candidates.jsonl", "evaluation.json", "sweep.json", "sharded_benchmark.json")]
    if any(not p.exists() for p in required):
        raise ValueError("run is incomplete")
    package = Path(__file__).parent
    result = {
        "config_sha256": sha256(config),
        "input_sha256": {p.name: sha256(p) for p in sorted(data.glob("train_*.tsv"))},
        "code_sha256": {p.name: sha256(p) for p in sorted(package.glob("*.py"))},
        "gallery_index_sha256": sha256(gallery / "gallery.sqlite"),
        "gallery_metadata_sha256": sha256(gallery / "index.json"),
        "output_sha256": {p.name: sha256(p) for p in required},
        "python": sys.version,
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
    }
    (run / "provenance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gallery-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(collect(a.data, a.gallery_dir, a.run_dir, a.config), indent=2))


if __name__ == "__main__":
    main()
