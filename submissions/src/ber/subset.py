"""Create a nonlockbox tuning subset from saved retrieval artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from itertools import groupby, zip_longest
from pathlib import Path

from .core import sha256
from .evaluate import evaluate, sweep
from .core import Config


def nonlockbox(parent: Path, folds: Path, out: Path, config: Config) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    selected = set()
    all_queries = set()
    with open(parent / "query_summary.jsonl", encoding="utf-8") as f:
        for line in f:
            all_queries.add(json.loads(line)["query"])
    with open(folds, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, _, role, _, _ in reader:
            if qid in all_queries and role != "lockbox":
                selected.add(qid)
    with open(parent / "query_summary.jsonl", encoding="utf-8") as sf, open(parent / "raw_candidates.jsonl", encoding="utf-8") as rf, \
         open(out / "query_summary.jsonl", "w", encoding="utf-8") as so, open(out / "raw_candidates.jsonl", "w", encoding="utf-8") as ro:
        for summaryline, rawline in zip_longest(sf, rf):
            if summaryline is None or rawline is None:
                raise ValueError("parent summary/raw count mismatch")
            qid = json.loads(summaryline)["query"]
            if qid != json.loads(rawline)["query"]:
                raise ValueError("parent summary/raw order mismatch")
            if qid in selected:
                so.write(summaryline)
                ro.write(rawline)
    with open(parent / "candidate_manifest.tsv", encoding="utf-8", newline="") as f, open(out / "candidate_manifest.tsv", "w", encoding="utf-8", newline="") as g:
        reader = csv.reader(f, delimiter="\t")
        writer = csv.writer(g, delimiter="\t", lineterminator="\n")
        writer.writerow(next(reader))
        for row in reader:
            if row[0] in selected:
                writer.writerow(row)
    (out / "gallery.sqlite").hardlink_to(parent / "gallery.sqlite")
    shutil.copy2(parent / "index.json", out / "index.json")
    report = {"parent_queries": len(all_queries), "tuning_queries": len(selected), "excluded_lockbox_queries": len(all_queries)-len(selected),
              "fold_manifest_sha256": sha256(folds), "parent_manifest_sha256": sha256(parent / "candidate_manifest.tsv")}
    (out / "partition.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    ev = evaluate(out, config)
    sw = sweep(out, config)
    report["evaluation"] = ev["overall"]
    report["sweep"] = sw
    (out / "partition.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--folds", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    result = nonlockbox(a.parent, a.folds, a.out, Config.load(a.config))
    print(json.dumps({"parent_queries": result["parent_queries"], "tuning_queries": result["tuning_queries"], "evaluation": result["evaluation"]}, indent=2))


if __name__ == "__main__":
    main()
