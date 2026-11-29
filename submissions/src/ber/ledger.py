"""Append immutable, hash-bound experiment entries; reject duplicate IDs."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from .core import sha256


def append_entry(ledger: Path, experiment_id: str, decision: str, config: Path, artifacts: Path, measurements: dict, notes: str) -> dict:
    if decision not in {"keep", "reject", "diagnostic"}:
        raise ValueError("decision must be keep, reject, or diagnostic")
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if json.loads(line)["experiment_id"] == experiment_id:
                raise ValueError(f"experiment ID already recorded: {experiment_id}")
    package = Path(__file__).parent
    entry = {
        "experiment_id": experiment_id,
        "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "decision": decision,
        "notes": notes,
        "config": json.loads(config.read_text(encoding="utf-8")),
        "config_sha256": sha256(config),
        "code_sha256": {p.name: sha256(p) for p in sorted(package.glob("*.py"))},
        "artifact_sha256": {p.name: sha256(p) for p in sorted(artifacts.iterdir()) if p.is_file() and p.suffix in {".json", ".tsv", ".jsonl", ".sqlite", ".txt"}},
        "measurements": measurements,
    }
    with ledger.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    return entry


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", type=Path, default=Path("experiments.jsonl"))
    p.add_argument("--id", required=True)
    p.add_argument("--decision", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--measurements", type=Path, required=True)
    p.add_argument("--notes", required=True)
    a = p.parse_args()
    measurements = json.loads(a.measurements.read_text(encoding="utf-8"))
    result = append_entry(a.ledger, a.id, a.decision, a.config, a.artifacts, measurements, a.notes)
    print(json.dumps({"experiment_id": result["experiment_id"], "decision": result["decision"], "artifact_count": len(result["artifact_sha256"])}))


if __name__ == "__main__":
    main()
