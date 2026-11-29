"""Parallel, resumable complete-test inference over disjoint query parts."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

from .infer_baseline import run


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--part-queries", type=int, default=5000)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.workers < 2:
        raise ValueError("parallel inference requires at least two workers")
    base = (a.test_dir, a.index, a.model_dir, a.out, a.work, a.part_queries)
    run(*base, prepare_only=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(run, *base, shards=a.workers, shard_id=i) for i in range(a.workers)]
        for future in concurrent.futures.as_completed(jobs):
            print(json.dumps(future.result()), flush=True)
    print(json.dumps(run(*base, merge_only=True), indent=2))


if __name__ == "__main__":
    main()
