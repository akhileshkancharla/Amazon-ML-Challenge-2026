"""Saved-artifact candidate recall and perfect-scorer oracle reports."""
from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from .core import Config, f05, sha256
from .retrieval import CHANNELS, prune


def percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    a = sorted(values)
    pos = (len(a)-1)*p
    lo = math.floor(pos)
    return a[lo] + (a[min(lo+1, len(a)-1)]-a[lo])*(pos-lo)


def _empty() -> dict:
    return {"queries": 0, "truth_edges": 0, "retrieved_edges": 0, "all_truth_retrieved": 0, "oracle_sum": 0.0, "candidate_pairs": 0}


def _add(bucket: dict, truth: set[str], candidates: set[str]) -> None:
    bucket["queries"] += 1
    bucket["truth_edges"] += len(truth)
    bucket["retrieved_edges"] += len(truth & candidates)
    bucket["all_truth_retrieved"] += truth <= candidates
    bucket["oracle_sum"] += f05(truth & candidates, truth)
    bucket["candidate_pairs"] += len(candidates)


def _finish(bucket: dict) -> dict:
    q = bucket["queries"]
    return {**bucket, "edge_recall": bucket["retrieved_edges"] / bucket["truth_edges"] if bucket["truth_edges"] else None,
            "all_truth_fraction": bucket["all_truth_retrieved"] / q if q else None,
            "candidate_oracle_macro_f05": bucket["oracle_sum"] / q if q else None,
            "mean_candidates": bucket["candidate_pairs"] / q if q else None}


def evaluate(out: Path, config: Config) -> dict:
    gallery = json.loads((out / "index.json").read_text(encoding="utf-8"))["gallery"]
    buckets = defaultdict(_empty)
    counts: list[int] = []
    missed = []
    with open(out / "query_summary.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            truth, candidate = set(row["truth"]), set(row["candidates"])
            counts.append(len(candidate))
            segments = ["all", "country:"+row["country"], "script:"+row["script"],
                        "missing_name:"+str(row["missing_name"]), "missing_address:"+str(row["missing_address"]),
                        "cardinality:"+("0" if len(truth)==0 else "1" if len(truth)==1 else "2" if len(truth)==2 else "3-4" if len(truth)<5 else "5+")]
            for segment in segments:
                _add(buckets[segment], truth, candidate)
            for source in (2, 3):
                prefix = f"S{source}-"
                _add(buckets[f"source:{source}"], {x for x in truth if x.startswith(prefix)}, {x for x in candidate if x.startswith(prefix)})
            if len(missed) < 100:
                for target in sorted(truth-candidate):
                    if len(missed) >= 100:
                        break
                    missed.append({"query": row["query"], "target": target, "country": row["country"], "script": row["script"], "candidate_count": len(candidate)})
    con = sqlite3.connect(out / "gallery.sqlite")
    for item in missed:
        source = int(item["target"][1])
        found = con.execute(f"SELECT name,address,country FROM records{source} WHERE entity_id=?", (item["target"],)).fetchone()
        item["target_record"] = {"name": found[0], "address": found[1], "country": found[2]} if found else None
    con.close()
    (out / "missed_links.json").write_text(json.dumps(missed, ensure_ascii=False, indent=2), encoding="utf-8")
    possible = buckets["all"]["queries"] * sum(x["indexed"] for x in gallery.values())
    all_result = _finish(buckets["all"])
    positives = all_result["queries"] - buckets["cardinality:0"]["queries"]
    all_result["all_truth_fraction_positive_queries"] = (all_result["all_truth_retrieved"]-buckets["cardinality:0"]["queries"]) / positives if positives else None
    all_result["candidate_count_p50"] = percentile(counts, .5)
    all_result["candidate_count_p95"] = percentile(counts, .95)
    all_result["candidate_count_p99"] = percentile(counts, .99)
    all_result["candidate_count_max"] = max(counts, default=0)
    all_result["reduction_ratio_gallery"] = 1 - all_result["candidate_pairs"]/possible if possible else None
    report = {"overall": all_result, "segments": {k: _finish(v) for k,v in sorted(buckets.items()) if k != "all"},
              "gallery": gallery, "source_artifacts": {p.name: sha256(p) for p in (out/"candidate_manifest.tsv", out/"query_summary.jsonl", out/"index.json")}}
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def sweep(out: Path, config: Config, multipliers: tuple[float, ...] = (.5, 1.0), caps: tuple[int, ...] = (40, 80, 160)) -> list[dict]:
    summary: dict[str, tuple[set[str], str]] = {}
    with open(out / "query_summary.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            summary[row["query"]] = (set(row["truth"]), row["country"])
    configs = [(scale, cap) for scale in multipliers for cap in caps]
    acc = {(scale, cap): _empty() for scale, cap in configs}
    with open(out / "raw_candidates.jsonl", encoding="utf-8") as raw_file:
        for line in raw_file:
            row = json.loads(line)
            truth = summary[row["query"]][0]
            for scale, cap in configs:
                maxks = {"name": config.max_name_k, "address": config.max_address_k, "combined": config.max_combined_k,
                         "suffix": config.max_suffix_k, "translit": config.max_translit_k, "rare": config.max_rare_k,
                         "numeric": config.max_numeric_k, "exact": config.max_exact_k, "rescue": config.rescue_k}
                filtered = {}
                for eid, entry in row["raw"].items():
                    channels = {ch: x for ch, x in entry["channels"].items() if x["rank"] <= max(1, round(maxks[ch]*scale))}
                    if channels:
                        filtered[eid] = {"source": entry["source"], "channels": channels}
                chosen, _ = prune(filtered, config, cap)
                _add(acc[(scale,cap)], truth, set(chosen))
    result = [{"topk_multiplier": scale, "cap_per_source": cap, **_finish(acc[(scale,cap)])} for scale,cap in configs]
    (out / "sweep.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
