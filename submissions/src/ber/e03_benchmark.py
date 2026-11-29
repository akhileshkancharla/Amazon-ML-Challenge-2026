"""Deterministic 1,000-query test-gallery residual retrieval capacity check."""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import sqlite3
import time
import unicodedata as ud
from collections import Counter
from pathlib import Path

import numpy as np

from .core import SOURCE_HEADER, read_tsv, sha256, stable_int
from .e03_experiment import peak_working_set
from .fast_blocks import open_index
from .pair_features import features
from .residual import channel_candidates

CHANNELS = ("transliteration", "address_ngrams", "rare_numeric")


def sample(test_dir: Path, candidates: Path, scores: Path, out: Path,
           blocks_dir: Path, count: int = 1000) -> dict:
    """Select weak queries by label-free saved E02 scores and neighborhood size."""
    heap = []
    weak = rows = pair_count = 0
    reasons = Counter()
    by_country = Counter()
    blocks = open_index(blocks_dir)
    with candidates.open(encoding="utf-8", newline="") as cf, scores.open(encoding="utf-8", newline="") as sf:
        cr, sr = csv.reader(cf, delimiter="\t"), csv.reader(sf, delimiter="\t")
        if next(cr) != ["source1_entity_id", "candidate_entity_ids"] or next(sr) != ["source1_entity_id", "candidate_entity_id", "score"]:
            raise ValueError("E02 manifest header changed")
        for qid, name, address, country in read_tsv(test_dir / "test_source1.tsv", SOURCE_HEADER):
            row = next(cr, None)
            if row is None or row[0] != qid or len(row) != 2:
                raise ValueError(f"candidate row mismatch at {qid}")
            ids = row[1].split(",") if row[1] else []
            vals = []
            for eid in ids:
                pair = next(sr, None)
                if pair is None or pair[:2] != [qid, eid]:
                    raise ValueError(f"scored pair mismatch at {qid}")
                vals.append((float(pair[2]), eid))
            vals.sort(key=lambda x: -x[0])
            flags = []
            if not vals or vals[0][0] < .70: flags.append("no_selected_matches")
            if not vals or vals[0][0] < .85: flags.append("low_best_probability")
            if len(ids) < 12: flags.append("small_neighborhood")
            if len(vals) > 1 and vals[0][0] < .95 and vals[0][0] - vals[1][0] < .15: flags.append("low_best_second_margin")
            if any(c.isalpha() and "LATIN" not in ud.name(c, "") for c in name + address): flags.append("non_latin_script")
            if not name.strip() or not address.strip(): flags.append("missing_field")
            if not flags and vals and vals[0][0] < .98:
                best_id = vals[0][1]
                target = blocks.execute("SELECT name,address,country FROM records WHERE entity_id=?", (best_id,)).fetchone()
                if target is None:
                    raise ValueError(f"E02 best candidate missing from test gallery: {best_id}")
                item = {"entity_id": best_id, "name": target[0], "address": target[1],
                        "country": target[2], "source": int(best_id[1]), "channels": {}}
                evidence = features((name,address,country),item)
                if abs(evidence[0]-evidence[1]) > .35:
                    flags.append("name_address_disagreement")
            if flags:
                weak += 1; reasons.update(flags); by_country[country] += 1
                key = -stable_int(qid, 37)
                item = (key, qid, name, address, country, ",".join(flags))
                if len(heap) < count: heapq.heappush(heap, item)
                elif key > heap[0][0]: heapq.heapreplace(heap, item)
            rows += 1; pair_count += len(ids)
            if rows % 200000 == 0:
                print(f"sampled weak gate through {rows:,} queries", flush=True)
        if next(cr, None) is not None or next(sr, None) is not None:
            raise ValueError("trailing E02 manifest rows")
    blocks.close()
    if len(heap) != count:
        raise ValueError(f"only {len(heap)} weak queries")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("query_id", "name", "address", "country", "weak_reasons"))
        for _, qid, name, address, country, flags in sorted(heap, key=lambda x: x[1]):
            w.writerow((qid, name, address, country, flags))
    result = {"test_queries": rows, "e02_candidate_pairs": pair_count, "weak_queries": weak,
              "weak_fraction": weak / rows, "weak_reasons": dict(reasons), "weak_by_country": dict(by_country),
              "sample_queries": count, "sample_sha256": sha256(out),
              "gate_limit": "exact weak gate except best-candidate retrieval-channel features are unnecessary for name/address similarity"}
    (out.parent / "weak_sample.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def benchmark(sample_file: Path, blocks_dir: Path, lexical_file: Path, out: Path) -> dict:
    index_meta = lexical_file.parent / "index.json"
    if not index_meta.exists():
        raise ValueError("incomplete test lexical index")
    expected = {"2": 4887273, "3": 5082316}
    if json.loads(index_meta.read_text(encoding="utf-8"))["source_rows"] != expected:
        raise ValueError("test lexical index does not contain every Source 2/3 record")
    blocks = open_index(blocks_dir)
    lexical = sqlite3.connect(f"file:{lexical_file.resolve().as_posix()}?mode=ro", uri=True)
    lexical.execute("PRAGMA cache_size=-131072")
    if any(lexical.execute(f"SELECT count(*) FROM records{s}").fetchone()[0] != expected[str(s)] for s in (2,3)):
        raise ValueError("test lexical row counts differ from index metadata")
    times = []
    added = []
    by_country = Counter()
    start = time.perf_counter()
    with sample_file.open(encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t"), 1):
            query = row["name"], row["address"], row["country"]
            t0 = time.perf_counter()
            ids = {item["entity_id"] for c in CHANNELS for item in channel_candidates(blocks, lexical, query, c)}
            times.append(time.perf_counter() - t0)
            added.append(len(ids))
            by_country[row["country"]] += 1
            if i % 100 == 0: print(f"benchmarked {i} weak test queries", flush=True)
    blocks.close(); lexical.close()
    n = len(times)
    a = np.asarray(times)
    sample_meta = json.loads((sample_file.parent / "weak_sample.json").read_text(encoding="utf-8"))
    result = {"sample_queries": n, "seconds": time.perf_counter() - start,
              "seconds_per_query_mean": float(a.mean()), "p50_seconds": float(np.quantile(a,.5)),
              "p90_seconds": float(np.quantile(a,.9)), "p99_seconds": float(np.quantile(a,.99)),
              "candidates_per_weak_query_mean": sum(added)/n, "sample_by_country": dict(by_country),
              "peak_working_set_bytes": peak_working_set(), "weak_sample_sha256": sha256(sample_file),
              "test_lexical_sha256": sha256(lexical_file),
              "projected_serial_residual_hours": a.mean()*sample_meta.get("weak_queries",sample_meta.get("weak_queries_from_fast_gate"))/3600,
              "projection_limit": "retrieval only; excludes E03 scoring, output generation, and validation"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("sample", "benchmark"), required=True)
    p.add_argument("--test-dir", type=Path, default=Path("../student_resource/dataset/test"))
    p.add_argument("--candidates", type=Path, default=Path("output/candidate_pairs.tsv"))
    p.add_argument("--scores", type=Path, default=Path("artifacts/e02_inference/scored_pairs.tsv"))
    p.add_argument("--sample", type=Path, default=Path("artifacts/e03_weak_benchmark/weak_sample.tsv"))
    p.add_argument("--blocks", type=Path, default=Path("artifacts/e02_test_blocks"))
    p.add_argument("--lexical", type=Path, default=Path("artifacts/e03_test_slim/gallery.sqlite"))
    p.add_argument("--out", type=Path, default=Path("artifacts/e03_weak_benchmark/benchmark.json"))
    a = p.parse_args()
    print(json.dumps(sample(a.test_dir, a.candidates, a.scores, a.sample, a.blocks) if a.stage == "sample"
                     else benchmark(a.sample, a.blocks, a.lexical, a.out), indent=2))


if __name__ == "__main__":
    main()
