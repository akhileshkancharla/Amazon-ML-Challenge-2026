"""Offline E00/E01 command line."""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import platform
import sys
import time
from pathlib import Path

from .core import Config, sha256
from .evaluate import evaluate, sweep
from .folds import make_folds
from .retrieval import build_index, select_queries, selected_truth, write_candidates


def peak_rss() -> int | None:
    if platform.system() != "Windows":
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform != "darwin" else 1)
        except ImportError:
            return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return int(c.PeakWorkingSetSize) if ok else None


def source_hashes(package: Path) -> dict:
    return {p.name: sha256(p) for p in sorted(package.glob("*.py"))}


def run_benchmark(data: Path, out: Path, config: Config) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    effective = dataclasses.asdict(config)
    cfgpath = out / "effective_config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text(encoding="utf-8")) != effective:
        raise ValueError("output directory contains a different config")
    cfgpath.write_text(json.dumps(effective, indent=2), encoding="utf-8")
    start = time.perf_counter()
    queries = select_queries(data, config.query_count, config.seed)
    truth = selected_truth(data / "train_ground_truth.tsv", set(queries))
    forced = set().union(*truth.values())
    print(f"Selected {len(queries)} queries, {len(forced)} forced truth targets", flush=True)
    index = build_index(data, out, config, forced)
    print(f"Indexed {index['gallery']}; {index['seconds']:.1f}s", flush=True)
    retrieval = write_candidates(out, data, config, queries, truth)
    print(f"Retrieved {retrieval['candidate_pairs']} pairs; {retrieval['seconds']:.1f}s", flush=True)
    evaluation = evaluate(out, config)
    results = sweep(out, config)
    elapsed = time.perf_counter()-start
    gallery = sum(x["indexed"] for x in index["gallery"].values())
    full_gallery = sum(x["seen"] for x in index["gallery"].values())
    artifacts = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != "gallery.sqlite" and not p.name.endswith("-wal") and not p.name.endswith("-shm")}
    report = {"seconds_total": elapsed, "peak_rss_bytes": peak_rss(), "disk_bytes": sum(p.stat().st_size for p in out.iterdir() if p.is_file()),
              "gallery_records": gallery, "full_gallery_records": full_gallery,
              "projected_full_gallery_disk_bytes_linear": round(index["disk_bytes"]*full_gallery/gallery) if gallery else None,
              "projected_full_query_seconds_at_sampled_gallery": round(retrieval["seconds"]*2206821/len(queries)) if queries else None,
              "projection_note": "Query projection assumes sampled gallery size; full-gallery postings may be slower. Disk projection is linear only.",
              "evaluation": evaluation["overall"], "sweep": results,
              "python": sys.version, "sqlite": __import__("sqlite3").sqlite_version,
              "code_hashes": source_hashes(Path(__file__).parent),
              "input_hashes": {p.name: sha256(p) for p in sorted(data.glob("train_*.tsv"))},
              "artifacts": artifacts}
    (out / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Offline E00/E01 entity-resolution foundation")
    p.add_argument("command", choices=("folds", "index", "benchmark", "evaluate", "sweep"))
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("../student_resource/dataset/train"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    config = Config.load(args.config)
    if args.command == "folds":
        result = make_folds(args.data, args.out, config)
    elif args.command == "index":
        # A full gallery needs no selected-label inclusion set. Avoid building
        # millions of query/truth Python objects solely to construct its index.
        forced = set()
        if config.gallery_fraction < 1:
            queries = select_queries(args.data, config.query_count, config.seed)
            truth = selected_truth(args.data / "train_ground_truth.tsv", set(queries))
            forced = set().union(*truth.values())
        args.out.mkdir(parents=True, exist_ok=True)
        effective = dataclasses.asdict(config)
        cfgpath = args.out / "effective_config.json"
        if cfgpath.exists() and json.loads(cfgpath.read_text(encoding="utf-8")) != effective:
            raise ValueError("output directory contains a different config")
        cfgpath.write_text(json.dumps(effective, indent=2), encoding="utf-8")
        result = build_index(args.data, args.out, config, forced)
    elif args.command == "benchmark":
        result = run_benchmark(args.data, args.out, config)
    elif args.command == "evaluate":
        result = evaluate(args.out, config)
    else:
        result = sweep(args.out, config)
    print(json.dumps(result if args.command in {"folds", "index"} else {"result": result.get("evaluation", result.get("overall", result))}, indent=2))


if __name__ == "__main__":
    main()
