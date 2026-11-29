"""Streaming equality check for persisted candidate rows and query summaries."""
from __future__ import annotations

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

from .core import sha256


def validate_manifest(out: Path) -> dict:
    manifest = out / "candidate_manifest.tsv"
    summary = out / "query_summary.jsonl"
    queries = pairs = 0
    with open(manifest, encoding="utf-8", newline="") as mf, open(summary, encoding="utf-8") as sf:
        reader = csv.reader(mf, delimiter="\t", strict=True)
        header = next(reader)
        expected = ["source1_entity_id", "candidate_entity_id", "source", "channel_membership", "channel_ranks_json", "retrieval_scores_json"]
        if header != expected:
            raise ValueError(f"manifest header mismatch: {header}")
        groups = iter(groupby(reader, key=lambda r: r[0]))
        upcoming = next(groups, None)
        previous_query = ""
        for line in sf:
            record = json.loads(line)
            qid = record["query"]
            if qid <= previous_query:
                raise ValueError("summary query IDs are not strictly sorted")
            previous_query = qid
            ids = []
            if upcoming is not None and upcoming[0] == qid:
                for row in upcoming[1]:
                    if len(row) != 6 or row[2] not in {"2", "3"} or not row[1].startswith(f"S{row[2]}-"):
                        raise ValueError(f"invalid candidate row for {qid}")
                    channels = set(row[3].split(","))
                    if channels != set(json.loads(row[4])) or channels != set(json.loads(row[5])):
                        raise ValueError(f"channel metadata mismatch for {qid}")
                    ids.append(row[1])
                upcoming = next(groups, None)
            if ids != sorted(set(ids)) or ids != record["candidates"]:
                raise ValueError(f"candidate set mismatch for {qid}")
            queries += 1
            pairs += len(ids)
        if upcoming is not None:
            raise ValueError("manifest has queries absent from summary")
    result = {"passed": True, "queries": queries, "pairs": pairs, "manifest_sha256": sha256(manifest), "summary_sha256": sha256(summary)}
    (out / "manifest_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(validate_manifest(a.out), indent=2))


if __name__ == "__main__":
    main()
