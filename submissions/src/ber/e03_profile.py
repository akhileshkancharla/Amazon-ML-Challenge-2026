"""Profile the fixed E03 weak-query sample without changing retrieval results."""
from __future__ import annotations

import argparse
import cProfile
import csv
import json
import pstats
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from .fast_blocks import open_index
from .pair_features import features
from .residual import channel_candidates, residual_features


class TimedCursor:
    def __init__(self, cursor, stats, key):
        self.cursor, self.stats, self.key = cursor, stats, key

    def fetchall(self):
        start = time.perf_counter()
        result = self.cursor.fetchall()
        self.stats[self.key]["fetch_seconds"] += time.perf_counter() - start
        self.stats[self.key]["rows"] += len(result)
        return result

    def fetchone(self):
        start = time.perf_counter()
        result = self.cursor.fetchone()
        self.stats[self.key]["fetch_seconds"] += time.perf_counter() - start
        self.stats[self.key]["rows"] += result is not None
        return result

    def __iter__(self):
        start = time.perf_counter()
        for item in self.cursor:
            self.stats[self.key]["rows"] += 1
            yield item
        self.stats[self.key]["fetch_seconds"] += time.perf_counter() - start


class TimedConnection:
    def __init__(self, inner, stats, database):
        self.inner, self.stats, self.database = inner, stats, database

    def execute(self, sql, args=()):
        key = f"{self.database}:{sql}"
        start = time.perf_counter()
        cursor = self.inner.execute(sql, args)
        self.stats[key]["execute_seconds"] += time.perf_counter() - start
        self.stats[key]["calls"] += 1
        return TimedCursor(cursor, self.stats, key)


def profile(sample: Path, blocks_dir: Path, lexical_file: Path, count: int, out: Path) -> dict:
    sql_stats = defaultdict(lambda: {"calls": 0, "rows": 0, "execute_seconds": 0.0, "fetch_seconds": 0.0})
    channel_stats = defaultdict(lambda: {"calls": 0, "seconds": 0.0, "returned": 0})
    raw_blocks = open_index(blocks_dir)
    raw_lexical = sqlite3.connect(f"file:{lexical_file.resolve().as_posix()}?mode=ro", uri=True)
    blocks = TimedConnection(raw_blocks, sql_stats, "blocks")
    lexical = TimedConnection(raw_lexical, sql_stats, "lexical")
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        with sample.open(encoding="utf-8", newline="") as f:
            for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
                if i >= count:
                    break
                query = row["name"], row["address"], row["country"]
                for channel in ("transliteration", "address_ngrams", "rare_numeric"):
                    start = time.perf_counter()
                    found = channel_candidates(blocks, lexical, query, channel)
                    metric = channel_stats[channel]
                    metric["seconds"] += time.perf_counter() - start
                    metric["calls"] += 1
                    metric["returned"] += len(found)
                    if i < min(20, count):
                        start = time.perf_counter()
                        for item in found:
                            features(query, item)
                            residual_features(query, item)
                        metric["pair_feature_seconds"] = metric.get("pair_feature_seconds", 0.0) + time.perf_counter() - start
                        metric["pair_feature_pairs"] = metric.get("pair_feature_pairs", 0) + len(found)
                if (i + 1) % 25 == 0:
                    print(f"profiled {i + 1}/{count}", flush=True)
    finally:
        profiler.disable()
        raw_blocks.close()
        raw_lexical.close()
    stats = pstats.Stats(profiler)
    rows = []
    for (file, line, function), (calls, primitive, own, total, _) in stats.stats.items():
        if "ber" in file or function in {"execute", "fetchall", "fetchone"}:
            rows.append({"function": f"{Path(file).name}:{line}:{function}", "calls": calls,
                         "own_seconds": own, "cumulative_seconds": total})
    result = {"queries": count, "channels": dict(channel_stats),
              "sql": dict(sorted(sql_stats.items(), key=lambda pair: -(pair[1]["execute_seconds"] + pair[1]["fetch_seconds"]))),
              "functions_by_own_time": sorted(rows, key=lambda x: -x["own_seconds"])[:40]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=Path, default=Path("artifacts/e03_weak_benchmark/weak_sample.tsv"))
    p.add_argument("--blocks", type=Path, default=Path("artifacts/e02_test_blocks"))
    p.add_argument("--lexical", type=Path, default=Path("artifacts/e03_test_slim/gallery.sqlite"))
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("artifacts/e03_weak_benchmark/profile.json"))
    a = p.parse_args()
    result = profile(a.sample, a.blocks, a.lexical, a.count, a.out)
    print(json.dumps({"queries": result["queries"], "channels": result["channels"],
                      "top_sql": list(result["sql"].items())[:6],
                      "top_functions": result["functions_by_own_time"][:12]}, indent=2))


if __name__ == "__main__":
    main()
