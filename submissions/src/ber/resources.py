"""Combine measured index/query costs with clearly labeled linear projections."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
from pathlib import Path


def physical_memory_bytes() -> int | None:
    if platform.system() != "Windows":
        return None
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                    ("total_pagefile", ctypes.c_ulonglong), ("available_pagefile", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong)]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    return int(status.total_physical) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def make_report(gallery_dir: Path, run_dir: Path, full_query_count: int, observed_peak_sum_bytes: int | None = None) -> dict:
    index = json.loads((gallery_dir / "index.json").read_text(encoding="utf-8"))
    run = json.loads((run_dir / "sharded_benchmark.json").read_text(encoding="utf-8"))
    indexed = sum(x["indexed"] for x in index["gallery"].values())
    full = sum(x["seen"] for x in index["gallery"].values())
    n_queries = run["evaluation"]["queries"]
    index_bytes = (gallery_dir / "gallery.sqlite").stat().st_size
    run_bytes_without_hardlink = sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file() and p.name != "gallery.sqlite")
    result = {
        "machine": {"cpu_logical_count": os.cpu_count(), "physical_memory_bytes": physical_memory_bytes(),
                    "disk_total_bytes": shutil.disk_usage(gallery_dir).total,
                    "disk_free_bytes_at_report": shutil.disk_usage(gallery_dir).free},
        "measured": {"indexed_gallery_records": indexed, "full_training_gallery_records": full,
                     "index_build_seconds": index["seconds"], "sharded_query_and_evaluation_seconds": run["seconds_total"],
                     "benchmark_queries": n_queries, "index_bytes": index_bytes,
                     "query_artifact_bytes_excluding_hardlink": run_bytes_without_hardlink,
                     "observed_sum_individual_process_peak_rss_bytes": observed_peak_sum_bytes},
        "linear_projections_not_measured": {
            "full_gallery_index_bytes": round(index_bytes*full/indexed),
            "full_gallery_index_build_seconds": round(index["seconds"]*full/indexed),
            "all_training_queries_seconds_at_sampled_gallery": round(run["seconds_total"]*full_query_count/n_queries),
            "all_training_candidate_pairs_at_sampled_gallery": round(run["evaluation"]["mean_candidates"]*full_query_count),
            "all_training_query_artifact_bytes_at_sampled_gallery": round(run_bytes_without_hardlink*full_query_count/n_queries)},
        "limitations": "Linear projections ignore larger postings, cache effects and source-dependent throughput. Full-gallery query time may be higher; process peak sum is a sampled upper bound, not a continuously monitored simultaneous peak. No full-training retrieval result is claimed."
    }
    (run_dir / "resources.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gallery-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--full-query-count", type=int, required=True)
    p.add_argument("--observed-peak-sum-bytes", type=int)
    a = p.parse_args()
    print(json.dumps(make_report(a.gallery_dir, a.run_dir, a.full_query_count, a.observed_peak_sum_bytes), indent=2))


if __name__ == "__main__":
    main()
