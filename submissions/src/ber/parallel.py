"""Parallel query sharding over one immutable, disk-backed gallery."""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import shutil
import time
from pathlib import Path

from .core import Config, sha256
from .evaluate import evaluate, sweep
from .retrieval import select_queries, selected_truth, write_candidates


def _worker(args: tuple) -> dict:
    out, data, config, queries, truth, gallery = args
    return write_candidates(out, data, config, queries, truth, gallery)


def run_sharded(data: Path, gallery_dir: Path, out: Path, config: Config, workers: int) -> dict:
    if workers < 2:
        raise ValueError("workers must be at least 2")
    out.mkdir(parents=True, exist_ok=True)
    effective = dataclasses.asdict(config)
    cfgpath = out / "effective_config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text(encoding="utf-8")) != effective:
        raise ValueError("output directory contains a different config")
    cfgpath.write_text(json.dumps(effective, indent=2), encoding="utf-8")
    gallery = gallery_dir / "gallery.sqlite"
    if not gallery.exists() or not (gallery_dir / "index.json").exists():
        raise ValueError("completed gallery index is required")
    start = time.perf_counter()
    queries = select_queries(data, config.query_count, config.seed)
    truth = selected_truth(data / "train_ground_truth.tsv", set(queries))
    ordered = sorted(queries)
    size = (len(ordered) + workers - 1) // workers
    jobs = []
    for i in range(workers):
        ids = ordered[i*size:(i+1)*size]
        if ids:
            jobs.append((out / f"shard{i:02}", data, config, {q: queries[q] for q in ids}, {q: truth[q] for q in ids}, gallery))
    worker_results = [None] * len(jobs)
    pending = []
    resumed_shards = 0
    for i, job in enumerate(jobs):
        shard = job[0]
        metadata = shard / "retrieval.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            files = {"manifest_sha256": shard / "candidate_manifest.tsv", "summary_sha256": shard / "query_summary.jsonl", "raw_sha256": shard / "raw_candidates.jsonl"}
            if saved["queries"] == len(job[3]) and all(p.exists() and sha256(p) == saved[key] for key,p in files.items()):
                worker_results[i] = saved
                resumed_shards += 1
                continue
        pending.append((i, job))
    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_worker, job): i for i, job in pending}
            for future in concurrent.futures.as_completed(futures):
                worker_results[futures[future]] = future.result()
    for filename in ("candidate_manifest.tsv", "query_summary.jsonl", "raw_candidates.jsonl"):
        with open(out / filename, "wb") as dest:
            for i, job in enumerate(jobs):
                with open(job[0] / filename, "rb") as source:
                    if i and filename.endswith(".tsv"):
                        source.readline()
                    shutil.copyfileobj(source, dest, 4*1024*1024)
    shutil.copy2(gallery_dir / "index.json", out / "index.json")
    # Evaluation reads the gallery directly; a hard link keeps the index in one
    # location on the same volume without making a second multi-GB copy.
    linked = out / "gallery.sqlite"
    if not linked.exists():
        linked.hardlink_to(gallery)
    elif not linked.samefile(gallery):
        raise ValueError("existing gallery link points to a different index")
    evaluation = evaluate(out, config)
    parameter_sweep = sweep(out, config)
    report = {"workers": workers, "seconds_total": time.perf_counter()-start,
              "seconds_scope": "current invocation only; excludes earlier interrupted work on reused shards",
              "resumed_shards": resumed_shards,
              "worker_seconds": [x["seconds"] for x in worker_results],
              "candidate_pairs": sum(x["candidate_pairs"] for x in worker_results),
              "manifest_sha256": sha256(out / "candidate_manifest.tsv"),
              "evaluation": evaluation["overall"], "sweep": parameter_sweep,
              "gallery_index_sha256": sha256(gallery), "gallery_index_bytes": gallery.stat().st_size}
    (out / "sharded_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--gallery-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    result = run_sharded(a.data, a.gallery_dir, a.out, Config.load(a.config), a.workers)
    print(json.dumps({"seconds_total": result["seconds_total"], "candidate_pairs": result["candidate_pairs"], "evaluation": result["evaluation"]}, indent=2))


if __name__ == "__main__":
    main()
