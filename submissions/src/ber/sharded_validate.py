"""Run the unchanged supplied validators in bounded-memory Source-1 shards.

The full-file streaming check must be run separately. Each shard contains the
same secondary test files (hard links), and a disjoint, ordered partition of
the original Source-1 and output rows. This keeps the official validator's
in-memory candidate map below the machine's commit limit.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(test_dir: Path, matching: Path, candidate: Path, work: Path,
            shard_queries: int, expected_queries: int) -> dict:
    if shard_queries < 1:
        raise ValueError("shard_queries must be positive")
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = work / "manifest.json"
    identity = {"matching_sha256": digest(matching), "candidate_sha256": digest(candidate),
                "source1_sha256": digest(test_dir / "test_source1.tsv"),
                "source2_sha256": digest(test_dir / "test_source2.tsv"),
                "source3_sha256": digest(test_dir / "test_source3.tsv"),
                "shard_queries": shard_queries, "expected_queries": expected_queries}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity:
            raise ValueError("existing validation shards belong to different inputs")
        for i in range(manifest["shards"]):
            base = work / f"shard_{i:02d}"
            if not all((base / name).is_file() for name in ("matching_results.tsv", "candidate_pairs.tsv", "test_source1.tsv", "test_source2.tsv", "test_source3.tsv")):
                raise ValueError(f"incomplete existing validation shard: {base}")
        return manifest
    if any(work.iterdir()):
        raise ValueError("validation work directory is nonempty without a manifest")
    total_shards = math.ceil(expected_queries / shard_queries)
    with ExitStack() as stack:
        source = stack.enter_context((test_dir / "test_source1.tsv").open(encoding="utf-8", newline=""))
        match = stack.enter_context(matching.open(encoding="utf-8", newline=""))
        cand = stack.enter_context(candidate.open(encoding="utf-8", newline=""))
        source_header, match_header, cand_header = source.readline(), match.readline(), cand.readline()
        if source_header.split("\t", 1)[0] != "entity_id" or match_header.rstrip("\r\n") != "source1_entity_id\tmatched_entity_ids" or cand_header.rstrip("\r\n") != "source1_entity_id\tcandidate_entity_ids":
            raise ValueError("unexpected input header")
        outputs = []
        for i in range(total_shards):
            base = work / f"shard_{i:02d}"
            base.mkdir()
            for name in ("test_source2.tsv", "test_source3.tsv"):
                os.link(test_dir / name, base / name)
                if not os.path.samefile(test_dir / name, base / name):
                    raise ValueError("secondary source hard-link verification failed")
            fs = [stack.enter_context((base / name).open("w", encoding="utf-8", newline=""))
                  for name in ("test_source1.tsv", "matching_results.tsv", "candidate_pairs.tsv")]
            for f, header in zip(fs, (source_header, match_header, cand_header)):
                f.write(header)
            outputs.append(fs)
        rows = 0
        for src_line, match_line, cand_line in itertools.zip_longest(source, match, cand):
            if src_line is None or match_line is None or cand_line is None:
                raise ValueError("input files have unequal row counts")
            src_id = src_line.split("\t", 1)[0]
            if src_id != match_line.split("\t", 1)[0] or src_id != cand_line.split("\t", 1)[0]:
                raise ValueError(f"input order/ID mismatch at row {rows + 1}")
            for f, line in zip(outputs[rows // shard_queries], (src_line, match_line, cand_line)):
                f.write(line)
            rows += 1
    if rows != expected_queries:
        raise ValueError(f"expected {expected_queries} Source-1 rows, got {rows}")
    manifest = {"identity": identity, "shards": total_shards, "queries": rows,
                "secondary_files_are_hardlinks": True}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate(work: Path, manifest: dict, strict: Path, official: Path) -> dict:
    status_path = work / "validation.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {"manifest_sha256": digest(work / "manifest.json"), "results": {}}
    if status["manifest_sha256"] != digest(work / "manifest.json"):
        raise ValueError("validation status belongs to a different shard manifest")
    for i in range(manifest["shards"]):
        base = work / f"shard_{i:02d}"
        for label, cmd in (
            ("strict", [sys.executable, str(strict), "--matching", str(base / "matching_results.tsv"), "--candidate", str(base / "candidate_pairs.tsv"), "--test-dir", str(base), "--official", str(official)]),
            ("official", [sys.executable, str(official), "--matching", str(base / "matching_results.tsv"), "--candidate", str(base / "candidate_pairs.tsv"), "--test-dir", str(base), "--check-ids"]),
        ):
            key = f"{i:02d}_{label}"
            if key in status["results"] and status["results"][key]["passed"]:
                continue
            result = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            passed = result.returncode == 0 and "WARNING:" not in result.stdout and ("STRICT PASS" if label == "strict" else "PASS") in result.stdout
            record = {"passed": passed, "exit_code": result.returncode, "output": result.stdout}
            status["results"][key] = record
            temp = status_path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
            temp.replace(status_path)
            print(f"shard {i + 1}/{manifest['shards']} {label}: {'PASS' if passed else 'FAIL'}", flush=True)
            if not passed:
                raise RuntimeError(f"{label} validator failed on shard {i}: {result.stdout[-4000:]}")
    status["passed"] = len(status["results"]) == 2 * manifest["shards"] and all(x["passed"] for x in status["results"].values())
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return {"passed": status["passed"], "shards": manifest["shards"], "queries": manifest["queries"],
            "strict_passes": sum(status["results"][f"{i:02d}_strict"]["passed"] for i in range(manifest["shards"])),
            "official_passes": sum(status["results"][f"{i:02d}_official"]["passed"] for i in range(manifest["shards"]))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--matching", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--strict", type=Path, required=True)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--shard-queries", type=int, default=175000)
    p.add_argument("--expected-queries", type=int, default=1732544)
    a = p.parse_args()
    manifest = prepare(a.test_dir, a.matching, a.candidate, a.work, a.shard_queries, a.expected_queries)
    print(json.dumps(validate(a.work, manifest, a.strict, a.official), indent=2))


if __name__ == "__main__":
    main()
