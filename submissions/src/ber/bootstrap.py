"""Query/component bootstrap intervals for sampled candidate recall and oracle."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .core import f05, sha256


def interval(values: list[float], p: float) -> float:
    a = sorted(values)
    index = p*(len(a)-1)
    lo = int(index)
    return a[lo] + (a[min(lo+1, len(a)-1)]-a[lo])*(index-lo)


def bootstrap(out: Path, seed: int = 71, replicates: int = 2000) -> dict:
    rows = []
    with open(out / "query_summary.jsonl", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            truth, candidates = set(item["truth"]), set(item["candidates"])
            rows.append((len(truth), len(truth & candidates), f05(truth & candidates, truth)))
    if not rows:
        raise ValueError("no queries")
    rng = random.Random(seed)
    recall_values, oracle_values = [], []
    for _ in range(replicates):
        truth_sum = hit_sum = 0
        oracle_sum = 0.0
        for _ in range(len(rows)):
            t, hit, score = rows[rng.randrange(len(rows))]
            truth_sum += t
            hit_sum += hit
            oracle_sum += score
        recall_values.append(hit_sum/truth_sum if truth_sum else 0.0)
        oracle_values.append(oracle_sum/len(rows))
    result = {"seed": seed, "replicates": replicates, "queries": len(rows), "summary_sha256": sha256(out / "query_summary.jsonl"),
              "edge_recall_ci95": [interval(recall_values, .025), interval(recall_values, .975)],
              "candidate_oracle_macro_f05_ci95": [interval(oracle_values, .025), interval(oracle_values, .975)],
              "interpretation": "Query bootstrap on the sampled transductive gallery; excludes uncertainty from full-gallery collisions and unobserved countries."}
    (out / "bootstrap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--replicates", type=int, default=2000)
    a = p.parse_args()
    print(json.dumps(bootstrap(a.out, a.seed, a.replicates), indent=2))


if __name__ == "__main__":
    main()
