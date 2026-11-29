"""Streaming per-channel positive coverage from saved raw candidate shards."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def analyze(out: Path, partial_shards: bool = False) -> dict:
    directories = sorted(out.glob("shard*")) if partial_shards else [out]
    covered, unique, retained, total = Counter(), Counter(), Counter(), 0
    misses = Counter()
    pruning = Counter()
    ablation_sets = {
        "core5": {"combined", "translit", "numeric", "exact", "suffix"},
        "core6_address": {"combined", "translit", "numeric", "exact", "suffix", "address"},
        "core7_name_address": {"combined", "translit", "numeric", "exact", "suffix", "address", "name"},
    }
    ablation_covered = Counter()
    queries = 0
    for directory in directories:
        with open(directory / "raw_candidates.jsonl", encoding="utf-8") as rf, open(directory / "query_summary.jsonl", encoding="utf-8") as sf:
            for rawline, summaryline in zip(rf, sf):
                raw, summary = json.loads(rawline), json.loads(summaryline)
                if raw["query"] != summary["query"]:
                    raise ValueError("raw and summary query mismatch")
                queries += 1
                kept = set(summary["candidates"])
                pruning.update(summary["pruning"])
                for target in summary["truth"]:
                    total += 1
                    channels = raw["raw"].get(target, {}).get("channels", {})
                    for label, subset in ablation_sets.items():
                        ablation_covered[label] += bool(set(channels) & subset)
                    if target not in kept:
                        reason = "pruned" if channels else "unretrieved"
                        misses[reason] += 1
                        misses[f"{reason}:country:{summary['country']}"] += 1
                        misses[f"{reason}:source:{target[:2]}"] += 1
                    for channel in channels:
                        covered[channel] += 1
                        if target in kept:
                            retained[channel] += 1
                    if len(channels) == 1:
                        unique[next(iter(channels))] += 1
    return {"queries": queries, "truth_edges": total, "raw_covered_by_channel": dict(covered),
            "retained_by_channel": dict(retained), "unique_raw_coverage": dict(unique),
            "misses": dict(misses), "pruning_counts": dict(pruning),
            "ablation_raw_coverage": {label: {"edges": ablation_covered[label], "recall": ablation_covered[label]/total if total else None} for label in ablation_sets}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial-shards", action="store_true")
    a = p.parse_args()
    result = analyze(a.out, a.partial_shards)
    if not a.partial_shards:
        (a.out / "channel_analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
